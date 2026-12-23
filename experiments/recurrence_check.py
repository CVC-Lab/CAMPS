"""Check R' <= eta_hat R + f(g) (rounding recurrence) on every trial of the
57 runs of verify_recursion.py, with true and with computed residuals, and
check the leaf's rounding constant on the inputs the solver gave it.

Usage: python -m experiments.recurrence_check [kappa,...]
Reads the constants from the archived results/verify_recursion.json and writes
recurrence_check.json to the results directory (see paths.py). A list of
condition numbers runs a part of the check and prints without writing."""
import json, math, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import torch
from camps import AdapterConfig, ApproxInverseSolver, CampsAdapter, DenseOperator, configure_backend
from experiments.matrices import dense_conditioned
from experiments.paths import archive_dir, results_dir
from experiments.verify_recursion import LAMBDA, T, U, gamma, norm2, rule_R3

F64 = torch.float64

class RecOp(DenseOperator):
    log = None
    def apply(self, x):
        if self.log is not None: self.log.append(x.clone())
        return super().apply(x)

class RecAdapter(CampsAdapter):
    def solve(self, g):
        self.op.log = []
        res = super().solve(g)
        self.calls.append((g.clone(), self.op.log[:-1], res)); self.op.log = None   # the last call recomputes the final residual
        return res

class RecLeaf(ApproxInverseSolver):
    def solve(self, h):
        res = super().solve(h); self.calls.append((h.clone(), res.correction.clone())); return res

def split(a):
    c = 134217729.0 * a; h = c - (c - a); return h, a - h

def true_res(A, g, Y):
    """||g - A y|| for each column y, accumulated in doubled FP64 precision."""
    s = g.unsqueeze(1).expand(-1, Y.shape[1]).clone(); e = torch.zeros_like(s)
    Ah, Al = split(A); Yh, Yl = split(Y)
    for j in range(A.shape[1]):
        a = A[:, j:j+1]; y = Y[j:j+1]; ah, al, yh, yl = Ah[:, j:j+1], Al[:, j:j+1], Yh[j:j+1], Yl[j:j+1]
        p = -(a * y); pe = -(((ah * yh - a * y) + ah * yl + al * yh) + al * yl)
        t = s + p; z = t - s; e += ((s - (t - z)) + (p - z)) + pe; s = t
    return torch.linalg.vector_norm(s + e, dim=0)

def edge(A, Aabs2, A2, eta, etahat, p, k, calls, dd):
    """Largest R'/(eta_hat R + f) over trials, true and computed, and how many ratios exceed eta_hat alone."""
    n = A.shape[0]; g1, gn = gamma(1, p), gamma(n + 1, p); out = dict(trials=0, true=0.0, comp=0.0, over=0, rej=0)
    lu = torch.linalg.lu_factor(A)
    for g, ys, res in calls:
        g = g.to(F64); Y = torch.stack([y.to(F64) for y in ys], 1)
        xg = float(torch.linalg.vector_norm(torch.linalg.lu_solve(*lu, g.unsqueeze(1))))
        G = float(torch.linalg.vector_norm(g)) + Aabs2 * xg
        f = ((1 + eta) * gn * G + g1 * A2 * xg) / (1 - g1 * k)
        R = true_res(A, g, Y) if dd else torch.linalg.vector_norm(g.unsqueeze(1) - A @ Y, dim=0)
        R = [float(v) for v in R]
        ev = [e for e in res.contract_record["events"] if "r_after" in e]
        assert len(ev) == len(R) - 1
        cur = 0
        for i, e in enumerate(ev):
            b = etahat * R[cur] + f
            out["trials"] += 1; out["true"] = max(out["true"], R[i+1] / b)
            out["comp"] = max(out["comp"], e["r_after"] / (etahat * e["r_before"] + f))
            out["over"] += R[i+1] > etahat * R[cur]
            if e["satisfied"]: cur = i + 1
            else: out["rej"] += 1
    return out

def main():
    configure_backend(); dev = "cuda" if torch.cuda.is_available() else "cpu"; n = 512
    d = json.load(open(os.path.join(archive_dir(), "verify_recursion.json"))); allout = []
    pick = set(sys.argv[1].split(",")) if len(sys.argv) > 1 else None
    for c in d["cases"]:
        if pick and str(int(c["kappa"])) not in pick: continue
        seed = int(300 + math.log10(c["kappa"]) * 10 + (0 if c["damp"] == 1.0 else 1))
        prob = dense_conditioned(n, kappa=c["kappa"], device=torch.device(dev), seed=seed); A64 = prob.A64
        A32 = A64.to(torch.float32); A16 = A32.to(torch.float16); b = prob.b64
        if c["adversarial"]: b = torch.linalg.svd(A64)[0][:, -1].contiguous()
        B16 = (torch.linalg.inv(A64) * c["damp"]).to(torch.float16)
        A32d, A16d, B16d = A32.to(F64), A16.to(F64), B16.to(F64)
        nm = [norm2(A64), norm2(A64.abs()), norm2(A32d), norm2(A32d.abs())]
        eta1 = c["T_mid"]
        for x in c["rows"]:
            leaf = RecLeaf(B16, DenseOperator(A16), label="approxinv"); leaf.calls = []
            mid = RecAdapter(RecOp(A32), leaf, AdapterConfig(J=x["J1"], tau=0.0, stag_h=10**9, on_violation="reject")); mid.calls = []
            root = RecAdapter(RecOp(A64), mid, AdapterConfig(J=90, tau=0.0, stag_h=10**9, on_violation="reject")); root.calls = []
            res = root.solve(b); h = [float(v) for v in res.residual_history]
            same = abs(h[1] / h[0] / x["eta_top_first"] - 1)
            r1 = rule_R3(eta1, n, 32, c["kappa2_32"], c["kappa_abs_32"], x["J1"])
            m = edge(A32d, nm[3], nm[2], eta1, r1["eta_hat"], 32, c["kappa2_32"], mid.calls, False)
            t = None
            if x["eta_top_bound"] < 1:
                eta0 = T(r1["theta"], U[32] + math.sqrt(n) * LAMBDA[32], c["delta_64_32"])
                t = edge(A64, nm[1], nm[0], eta0, x["eta_top_bound"], 64, c["kappa2_64"], root.calls, True)
            H = torch.stack([q[0].to(F64) for q in leaf.calls], 1); D = torch.stack([q[1].to(F64) for q in leaf.calls], 1)
            hn = torch.linalg.vector_norm(H, dim=0)
            ed = float((torch.linalg.vector_norm(A16d @ (D - B16d @ H), dim=0) / hn).max()); lf = float((torch.linalg.vector_norm(H - A16d @ D, dim=0) / hn).max())
            row = dict(kappa=c["kappa"], damp=c["damp"], adversarial=c["adversarial"], J1=x["J1"], repro=same, mid=m, top=t,
                       leaf_calls=len(leaf.calls), rho=c["theta16_mv_rounding"], rho_solver=ed, theta16=c["theta16"], leaf_factor_solver=lf)
            allout.append(row)
            print("k%.0e d%.1f a%d J%2d repro %.1e | mid n%4d rej%3d true %.3f comp %.3f over %3d |"%(c["kappa"],c["damp"],c["adversarial"],x["J1"],same,m["trials"],m["rej"],m["true"],m["comp"],m["over"]),
                  "top none |" if t is None else "top n%3d true %.3f comp %.3f over %d |"%(t["trials"],t["true"],t["comp"],t["over"]),
                  "leaf %4d rho %.2e solver %.2e theta %.4f solver %.4f"%(len(leaf.calls),c["theta16_mv_rounding"],ed,c["theta16"],lf), flush=True)
    if pick is None:
        out = os.path.join(results_dir(), "recurrence_check.json")
        with open(out, "w") as fh:
            json.dump({"experiment": "recurrence_check", "torch": torch.__version__,
                       "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None,
                       "runs": allout}, fh, indent=1)
        print("wrote", out)

if __name__ == "__main__":
    main()
