"""Transport with uneven, drifting coefficients in a closed box.

--steps   Implicit time stepping on a 16^3 grid with growing steps. The child of
          the adapter is an FP16 approximate inverse, which contracts for small
          steps and stops contracting for large ones. Runs the adapter with the
          test enforced, logged, and enforced with an FP32 LU fallback, against
          FP64 and FP32 factorizations, and checks the error bound over all steps.
--grids   One step on finer grids with the flow fixed in physical units: the
          sparse trees in mixed precision and in FP64, against GMRES in FP64.
--ilu     The same grids with an ILU-preconditioned GMRES in FP64 (SciPy, on
          the CPU), with a tuned drop tolerance.

Every result is checked with an independent FP64 residual. Three problems with
independent random coefficients per case.

Usage: python -m experiments.transport_drift --steps | --grids | --ilu
"""
from __future__ import annotations

import argparse
import os
import statistics as st
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

from camps import AdapterConfig, CampsAdapter, FGMRESSolver
from camps.base_solvers import ApproxInverseSolver, DenseLUSolver
from camps.contracts import ResidualContract
from camps.operators import DenseOperator

from . import instances as I
from . import matched_controls as M
from .harness import _quantiles, _residual_fp64, save_results
from .matrices import Problem, _manufactured_rhs
from .nodes import ZeroGuardPreconditioner
from .paths import results_dir
from .recurrence_check import true_res

F64, F32, F16 = torch.float64, torch.float32, torch.float16
TOL, SPEED = 1e-10, 50.0
SEEDS = (1, 2, 3)


def smooth_field(g, seed, modes=4):
    """Random smooth field on cell centers with values in [-1, 1]."""
    rng = np.random.default_rng(seed)
    x = (np.arange(g) + 0.5) / g
    X = np.meshgrid(x, x, x, indexing="ij")
    f = np.zeros((g, g, g))
    for _ in range(12):
        k = rng.integers(0, modes + 1, 3)
        ph = rng.uniform(0, 2 * np.pi, 3)
        f += rng.normal() * np.prod([np.cos(np.pi * k[a] * X[a] + ph[a]) for a in range(3)], axis=0)
    return f / np.abs(f).max()


def transport_csr(g, rate, speed, angle, contrast=1.0, aniso=0.1, seed=1, drift=0.0):
    """One implicit step of du/dt = div(D grad u) - div(c u) in a closed box.

    Finite volumes with first-order upwinding, times h^2, rows divided by the
    diagonal. rate = 1/dt. D = 10^(contrast*field/2) diag(1, 1, aniso), harmonic
    means on faces. drift in [0, 1] moves the field toward a second random field. The flow c is divergence free, has no normal component on the
    walls, turns with ``angle``, and is fixed in physical units under refinement.
    Returns the matrix and the row scaling."""
    h = 1.0 / g
    f = (1 - drift) * smooth_field(g, seed) + drift * smooth_field(g, seed + 100)
    k = 10.0 ** (0.5 * contrast * f)
    c, f = (np.arange(g) + 0.5) * h, np.arange(1, g) * h      # centers, inner faces
    S, C = np.sin, np.cos
    pi = np.pi
    ct, st = np.cos(angle), np.sin(angle)

    def normal(axis):
        ax = [c, c, c]
        ax[axis] = f
        X, Y, Z = np.meshgrid(*ax, indexing="ij")
        if axis == 0:
            return ct * S(pi * X) * C(pi * Y) + st * S(pi * X) * C(pi * Z)
        if axis == 1:
            return -ct * C(pi * X) * S(pi * Y)
        return -st * C(pi * X) * S(pi * Z)

    idx = np.arange(g ** 3).reshape(g, g, g)
    diag = np.full((g, g, g), rate * h * h)
    R, Co, V = [], [], []
    for a, d in enumerate((1.0, 1.0, aniso)):
        lo = tuple(slice(0, -1) if i == a else slice(None) for i in range(3))
        hi = tuple(slice(1, None) if i == a else slice(None) for i in range(3))
        face = d * 2 * k[lo] * k[hi] / (k[lo] + k[hi])
        q = speed * h * normal(a)                             # flow from lo to hi
        diag[lo] += face + np.maximum(q, 0)
        diag[hi] += face + np.maximum(-q, 0)
        R += [idx[lo].ravel(), idx[hi].ravel()]
        Co += [idx[hi].ravel(), idx[lo].ravel()]
        V += [(-face + np.minimum(q, 0)).ravel(), (-face - np.maximum(q, 0)).ravel()]
    i = idx.ravel()
    A = sp.coo_matrix((np.concatenate(V + [diag.ravel()]), (np.concatenate(R + [i]), np.concatenate(Co + [i]))),
                      shape=(g ** 3,) * 2).tocsr()
    scale = 1.0 / diag.ravel()
    A = (sp.diags(scale) @ A).tocsr()
    A.sort_indices()
    return A, scale


def as_problem(A, name, device, seed=0, b=None, **meta):
    n = A.shape[0]
    crow = torch.tensor(A.indptr, dtype=torch.int64, device=device)
    col = torch.tensor(A.indices, dtype=torch.int64, device=device)
    vals = torch.tensor(A.data, dtype=torch.float64, device=device)
    csr = torch.sparse_csr_tensor(crow, col, vals, size=(n, n))
    x = None
    if b is None:
        b, x = _manufactured_rhs(lambda v: csr @ v, n, device, seed)
    p = Problem(name=name, kind="sparse", n=n, A64=A, b64=b, x_star=x, device=torch.device(device),
                meta={**meta, "spd": False, "nnz": int(A.nnz)})
    p._cache["crow"], p._cache["col"], p._cache["diag64_np"] = crow, col, A.diagonal()
    p._cache[("csr", torch.float64)] = (crow, col, vals, torch.tensor(A.diagonal(), dtype=torch.float64, device=device))
    return p


def norm2(apply, applyT, n, dev, its=60):
    v = torch.randn(n, dtype=F64, device=dev, generator=torch.Generator(dev).manual_seed(0))
    for _ in range(its):
        v = applyT(apply(v))
        v /= torch.linalg.vector_norm(v)
    return float(torch.linalg.vector_norm(apply(v)))


def timed(f, reps=5, warm=1):
    ts, r = [], None
    for i in range(reps + warm):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        r = f()
        torch.cuda.synchronize()
        if i >= warm:
            ts.append((time.perf_counter() - t0) * 1e3)
    return r, _quantiles(ts)


class Recorder:
    """Keep every iterate whose residual the adapter evaluates."""

    def __init__(self, op):
        self.op, self.ys = op, []

    def __getattr__(self, k):
        return getattr(self.op, k)

    def apply(self, x):
        self.ys.append(x.clone())
        return self.op.apply(x)


def audit(A, g, make):
    """Rerun once and compare each decision with residuals of twice the precision of FP64."""
    rec = Recorder(DenseOperator(A))
    res = make(rec).solve(g)
    ev = [e for e in res.contract_record["events"] if "r_after" in e]
    R = [float(v) for v in true_res(A, g, torch.stack(rec.ys[:len(ev) + 1], 1))]
    out, cur = dict(attempts=len(res.accepted), rejected=0, first_rejected=None, false_accepts=0, false_rejects=0,
                    worst_ratio=0.0), 0
    for i, e in enumerate(ev):
        up, ok = R[i + 1] > R[cur], res.accepted[i] is not False
        out["worst_ratio"] = max(out["worst_ratio"], R[i + 1] / R[cur])
        out["false_accepts"] += ok and R[i + 1] > R[cur] * (1 + 1e-12)
        out["false_rejects"] += (not ok) and not up
        if ok:
            cur = i + 1
        else:
            out["rejected"] += 1
            out["first_rejected"] = out["first_rejected"] or i + 1
    return out


def steps(dev, g=16, rates=tuple(np.geomspace(1e2, 1e-3, 11)[:10])):
    n, h = g ** 3, 1.0 / g
    c = (np.arange(g) + 0.5) * h
    X, Y, Z = np.meshgrid(c, c, c, indexing="ij")
    cfg = lambda tol=TOL, **k: AdapterConfig(J=60, tau=tol, scaling="pow2", stag_h=3, **k)
    records, traj = [], []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        p0 = rng.uniform(0.25, 0.75, 3)
        u = torch.tensor(np.exp(-60 * ((X - p0[0]) ** 2 + (Y - p0[1]) ** 2 + (Z - p0[2]) ** 2)).ravel() + 0.01,
                         device=dev)
        mass0 = float(u.sum())
        tols = (1e-4, 1e-6, 1e-8, 1e-10)
        runs = {t: dict(x=u.clone(), bound=0.0, prod=1.0) for t in tols}
        for k, rate in enumerate(rates):
            A, s = transport_csr(g, rate, SPEED, 0.6 + 0.2 * k, seed=seed, drift=k / (len(rates) - 1))
            sc = torch.tensor(s * rate * h * h, device=dev)
            b = sc * u
            D = torch.tensor(A.toarray(), device=dev)
            op = DenseOperator(D)
            inv, t_inv = timed(lambda: ApproxInverseSolver.from_matrix(D, F16), 3)
            lu32, t_32 = timed(lambda: DenseLUSolver(DenseOperator(D.to(F32)), pivot_tol=0.0), 3)
            lu64, t_64 = timed(lambda: torch.linalg.lu_factor(D), 3)
            solve = lambda v: torch.linalg.lu_solve(*lu64, v.unsqueeze(1)).squeeze(1)
            solveT = lambda v: torch.linalg.lu_solve(*lu64, v.unsqueeze(1), adjoint=True).squeeze(1)
            nA = norm2(lambda v: D @ v, lambda v: D.T @ v, n, dev)
            kappa = nA * norm2(solve, solveT, n, dev)
            nB = norm2(lambda v: solve(sc * v), lambda v: sc * solveT(v), n, dev)       # ||B^-1||, B = I + dt K
            fits = float(torch.isfinite(inv.B).all())
            make = {
                "inv16": lambda o: CampsAdapter(o, inv, cfg()),
                "inv16 logged": lambda o: CampsAdapter(o, inv, cfg(contract=M.LoggedContract())),
                "inv16|lu32": lambda o: CampsAdapter(o, inv, cfg(on_violation="fallback", fallback_solver=lu32)),
                "lu32": lambda o: CampsAdapter(o, lu32, cfg()),
            }
            setup = {"inv16": t_inv, "inv16 logged": t_inv, "lu32": t_32, "lu64": t_64}
            row = {}
            for name, f in make.items():
                ad = f(op)
                r, q = timed(lambda: ad.solve(b))
                row[name] = dict(status=r.status.value, solve_ms=q, rel_res=float(
                    torch.linalg.vector_norm(b - D @ r.correction) / torch.linalg.vector_norm(b)), **audit(D, b, f))
            for name in ("inv16", "inv16|lu32"):
                gd = ZeroGuardPreconditioner(make[name](op))
                gd.inner.cfg.J, gd.inner.cfg.tau = 2, 1e-8
                kr = FGMRESSolver(op, tol=TOL, restart=30, maxiter=200, preconditioner=gd)

                def run():
                    gd.reset()
                    return kr.solve(b)
                r, q = timed(run)
                row["fgmres[" + name + "]"] = dict(status=r.status.value, solve_ms=q, outer=int(r.iterations),
                                                   guards=gd.substitutions, rel_res=float(torch.linalg.vector_norm(
                                                       b - D @ r.correction) / torch.linalg.vector_norm(b)))
            x64, q = timed(lambda: solve(b))
            row["lu64"] = dict(status="direct", solve_ms=q, rel_res=float(
                torch.linalg.vector_norm(b - D @ x64) / torch.linalg.vector_norm(b)))
            gm = M.gmres64(as_problem(A, "t", dev, b=b))
            gm["solver"].maxiter = 600                       # 20 restart cycles
            r, q = timed(lambda: M.solve(gm, b), 1, 0)
            row["gmres64 jacobi"] = dict(status=r.status.value, solve_ms=q, outer=int(r.iterations))
            bn = b.cpu().numpy()
            row["ilu-gmres cpu"] = min((ilu_gmres(A, bn, d) for d in (1e-1, 1e-2, 1e-3, 1e-4)),
                                       key=lambda z: (z["rel_res"] > TOL * 1.01, z["setup_ms"] + z["solve_ms"]))
            records.append(dict(seed=seed, step=k, dt=1 / rate, kappa=kappa, kappa_u16=kappa * 2.0 ** -11,
                                kappa_u32=kappa * 2.0 ** -24, inverse_fits=fits, norm_Binv=nB,
                                max_entry=float(D.abs().max()), setup_ms=setup, methods=row))
            # trajectories: each tolerance continues from its own state
            for tol, q in runs.items():
                bt = sc * q["x"]
                r = CampsAdapter(op, inv, cfg(tol, on_violation="fallback", fallback_solver=lu32)).solve(bt)
                if r.status.value != "success":              # overflow is a failure, not a rejection
                    r = CampsAdapter(op, lu32, cfg(tol)).solve(bt)
                    q["switched"] = q.get("switched", 0) + 1
                assert r.status.value == "success", (seed, k, tol, r.status)
                res = torch.linalg.vector_norm((bt - D @ r.correction) / sc)
                q["bound"] += float(res)      # rows and columns of B sum to 1 and B^-1 >= 0, so ||B^-1|| = 1
                q["x"] = r.correction
            for _ in range(2):
                x64 = x64 + solve(b - D @ x64)
            u = x64
            for tol, q in runs.items():
                traj.append(dict(seed=seed, step=k, tol=tol, error=float(torch.linalg.vector_norm(q["x"] - u)),
                                 bound=q["bound"], switched=q.get("switched", 0), norm_u=float(torch.linalg.vector_norm(u)),
                                 mass_error=abs(float(q["x"].sum()) - mass0) / mass0))
            e = row["inv16|lu32"]
            print(f"seed {seed} step {k:2d} ku16 {kappa * 2.0 ** -11:8.2e} | " + " | ".join(
                f"{m}: {v['status'][:4]} {v.get('attempts', v.get('outer', ''))} r{v.get('rejected', '')} "
                f"fa{v.get('false_accepts', '')} g{v.get('guards', '')} "
                f"{v['solve_ms']['median'] if isinstance(v['solve_ms'], dict) else v['solve_ms']:.0f}" for m, v in row.items()), flush=True)
        print("  trajectory", [(t["tol"], "%.1e" % t["error"], "%.1e" % t["bound"], "%.0e" % t["mass_error"])
                               for t in traj[-4:]], flush=True)
    save_results(os.path.join(results_dir(), "transport_steps.json"), "transport_steps",
                 dict(cases=records, trajectories=traj))


def ilu_gmres(A, b, drop, tol=TOL):
    t0 = time.perf_counter()
    f = spla.spilu(A.tocsc(), drop_tol=drop, fill_factor=20)
    t1 = time.perf_counter()
    k = [0]
    x, info = spla.gmres(A, b, rtol=tol * 0.5, restart=30, maxiter=50, M=spla.LinearOperator(A.shape, f.solve),
                         callback=lambda _: k.__setitem__(0, k[0] + 1), callback_type="pr_norm")
    t2 = time.perf_counter()
    return dict(status="success" if info == 0 else "max_steps", setup_ms=(t1 - t0) * 1e3, solve_ms=(t2 - t1) * 1e3, iterations=k[0], fill=f.nnz / A.nnz,
                rel_res=float(np.linalg.norm(b - A @ x) / np.linalg.norm(b)), drop=drop)


def grids(dev, sizes=(32, 48, 64, 96, 128), rate=1e3, reps=3):
    records = []
    methods = {"gmres64": M.gmres64, "cascade mixed": M.cascade, "cascade fp64": lambda p: M.cascade(p, mixed=False),
               "f3r mixed": M.f3r, "f3r fp64": lambda p: M.f3r(p, mixed=False),
               "apex mixed": M.apex, "apex fp64": lambda p: M.apex(p, mixed=False)}
    for g in sizes:
        for seed in SEEDS:
            A, _ = transport_csr(g, rate, SPEED, 0.6, contrast=2.0, seed=seed)
            p = as_problem(A, f"transport-g{g}-s{seed}", dev, seed=700 + seed)
            v16 = A.data.astype(np.float16).astype(np.float64)
            fp16_error = float(np.abs(v16 / A.data - 1).max())
            built = {k: f(p) for k, f in methods.items()}
            ts, last, order = {k: [] for k in built}, {}, list(built)
            for i in range(reps + 1):
                for k in (order if i % 2 else order[::-1]):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    last[k] = M.solve(built[k], p.b64)
                    torch.cuda.synchronize()
                    if i:
                        ts[k].append((time.perf_counter() - t0) * 1e3)
            for k, m in built.items():
                r = M.solve(m, p.b64)
                records.append(dict(grid=g, seed=seed, method=k, fp16_entry_error=fp16_error, status=r.status.value, outer=int(r.iterations),
                                    rejected=M.rejected(r), guards=sum(z.substitutions for z in m["guards"]),
                                    solve_ms=_quantiles(ts[k]), matvecs={q: v["matvec"] for q, v in m["reg"].items()},
                                    rel_res=float(_residual_fp64(p, r.correction) / torch.linalg.vector_norm(p.b64))))
            print(f"g {g} seed {seed} | " + " | ".join(
                f"{x['method']} {x.get('outer', x.get('iterations'))} r{x.get('rejected', '')} "
                f"{x['solve_ms']['median'] if isinstance(x['solve_ms'], dict) else x['solve_ms']:.0f}ms {x['rel_res']:.0e}"
                for x in records if x["grid"] == g and x["seed"] == seed), flush=True)
            del built, last, p
            torch.cuda.empty_cache()
    save_results(os.path.join(results_dir(), "transport_grids.json"), "transport_grids", records)


def ilu(dev, sizes=(32, 48, 64, 96), rate=1e3, drops=(0.4, 0.2, 0.1, 0.05, 0.01)):
    """ILU-GMRES in FP64 on the CPU. The drop tolerance with the shortest total time
    on the first problem of each grid is kept (96^3 takes the value of 64^3)."""
    records, best = [], None
    for g in sizes:
        for seed in SEEDS:
            A, _ = transport_csr(g, rate, SPEED, 0.6, contrast=2.0, seed=seed)
            b = as_problem(A, "t", dev, seed=700 + seed).b64.cpu().numpy()
            tune = seed == SEEDS[0] and g <= 64
            tries = [ilu_gmres(A, b, d) for d in (drops if tune else (best,))]
            z = min(tries, key=lambda z: (z["rel_res"] > TOL * 1.01, z["setup_ms"] + z["solve_ms"]))
            best = z["drop"]
            records.append(dict(grid=g, seed=seed, method="ilu-gmres cpu", tries=tries if tune else None, **z))
            print(f"ilu g {g} seed {seed}", {k: float(f"{v:.3g}") for k, v in z.items()}, flush=True)
    save_results(os.path.join(results_dir(), "transport_ilu.json"), "transport_ilu", records)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", action="store_true")
    ap.add_argument("--grids", action="store_true")
    ap.add_argument("--sizes", default="32,48,64,96,128")
    ap.add_argument("--ilu", action="store_true")
    a = ap.parse_args()
    from camps.diagnostics import configure_backend
    configure_backend()
    dev = torch.device("cuda")
    if a.steps:
        steps(dev)
    if a.ilu:
        ilu(dev)
    if a.grids:
        grids(dev, tuple(int(x) for x in a.sizes.split(",")))


if __name__ == "__main__":
    main()
