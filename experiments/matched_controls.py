"""Matched controls for the nested sparse solvers.

Each contrast changes one mechanism and keeps the tree, restart lengths,
tolerances, and budgets of the sparse hierarchy (CAMPS-Cascade):

  precision   FP64/FP32/FP16 levels, or every level in FP64
  checks      a rejected correction is rolled back (enforced), or the test is
              evaluated and logged and every correction is kept (logged)
  stopping    inner solvers stop on their tolerances (tolerance), or run fixed
              counts equal to the rounded means of the tolerance run (fixed)

F3R and CAMPS-Apex also run with every level in FP64. The grammar of the paper
reserves equal-precision edges for fallback, so the FP64 trees use the explicit
wrappers below. Every run ends with an independent FP64 residual check.

Methods are timed in alternating order, so slow drift affects all of them.

Usage: python -m experiments.matched_controls [--counts | --products] [--main] [--cases 32:2,48:20] [--reps 15]
"""
from __future__ import annotations

import argparse
import os
import statistics as st
import time
from typing import Dict, List

import torch

from camps import AdapterConfig, CampsAdapter, FGMRESSolver
from camps.contracts import ResidualContract
from camps.base_solvers import SolverNode

from . import instances as I
from .harness import _quantiles, _residual_fp64, save_results
from .matrices import sparse_problem
from .nodes import CastBridge, DiagJacobiSolver, RichardsonSolver, ZeroGuardPreconditioner, reset_counts
from .paths import results_dir

F64, F32, F16 = torch.float64, torch.float32, torch.float16
TOL = 1e-10


class _Lower(SolverNode):
    """Placeholder child that satisfies the type rule during construction."""
    is_fixed = True

    def __init__(self, device):
        self.dtype, self.device, self.name = F32, device, "placeholder"

    def solve(self, rhs):
        raise RuntimeError("placeholder child was called")


class EqualPrecisionAdapter(CampsAdapter):
    """The adapter loop with parent and child in one precision: no scaling and
    no cast, with the same residuals, acceptance test, and budgets."""

    def __init__(self, op, child, config):
        super().__init__(op, _Lower(op.device), config)
        self.child, self.child_spec = child, self.parent_spec
        self.name = f"IR[{self.parent_spec.name}={self.parent_spec.name}]({child.name})"


class LoggedContract(ResidualContract):
    """Evaluate the acceptance test, count violations, and keep the correction."""

    def check(self, r_before, r_after, parent_dtype):
        ok = super().check(r_before, r_after, parent_dtype)
        LOG["tests"] += 1
        LOG["violations"] += int(not bool(ok.all()))
        return torch.ones_like(ok)


LOG = {"tests": 0, "violations": 0}


class Tally(SolverNode):
    """Count calls and iterations of an inner solver."""
    is_fixed = False

    def __init__(self, inner):
        self.inner, self.dtype, self.device, self.name = inner, inner.dtype, inner.device, inner.name
        self.its: List[int] = []

    def solve(self, rhs):
        r = self.inner.solve(rhs)
        self.its.append(int(r.iterations))
        return r


def _adapter(op, child, cfg):
    return (EqualPrecisionAdapter if child.dtype == op.dtype else CampsAdapter)(op, child, cfg)


def cascade(prob, mixed=True, logged=False, fixed=None):
    d = (F64, F32, F16) if mixed else (F64, F64, F64)
    reg: Dict = {}
    ops = [I._sparse_op(prob, t, reg) for t in d]
    contract = LoggedContract if logged else ResidualContract
    n_mid, n_leaf = fixed if fixed else (60, 20)
    ft = 0.0 if fixed else 1.0
    leaf = Tally(FGMRESSolver(ops[2], tol=5e-2 * ft, atol=0.0, restart=10, maxiter=n_leaf,
                              preconditioner=DiagJacobiSolver(ops[2], ops[2].diagonal)))
    inner = _adapter(ops[1], leaf, AdapterConfig(J=2, tau=1e-4 * ft, scaling="pow2", contract=contract()))
    g1 = ZeroGuardPreconditioner(inner)
    mid = Tally(FGMRESSolver(ops[1], tol=1e-4 * ft, atol=0.0, restart=20, maxiter=n_mid, preconditioner=g1))
    outer = _adapter(ops[0], mid, AdapterConfig(J=2, tau=1e-8 * ft, scaling="pow2", contract=contract()))
    g0 = ZeroGuardPreconditioner(outer)
    root = FGMRESSolver(ops[0], tol=TOL, restart=30, maxiter=1500, preconditioner=g0)
    return dict(solver=root, reg=reg, tallies=dict(mid=mid, leaf=leaf), guards=[g0, g1])


def f3r_body(prob, mixed, m2, m3, sweeps, reg):
    d = (F64, F32, F16) if mixed else (F64, F64, F64)
    ops = [I._sparse_op(prob, t, reg) for t in d]
    bridge = (lambda t, s: CastBridge(t, s)) if mixed else (lambda t, s: s)
    leaf = FGMRESSolver(ops[2], tol=0.0, atol=0.0, restart=m3, maxiter=m3,
                        preconditioner=RichardsonSolver(ops[2], ops[2].diagonal, sweeps=sweeps))
    mid = FGMRESSolver(ops[1], tol=0.0, atol=0.0, restart=m2, maxiter=m2,
                       preconditioner=bridge(ops[1].dtype, leaf))
    return ops, bridge, mid


def f3r(prob, mixed=True, m2=10, m3=5, sweeps=2):
    reg: Dict = {}
    ops, bridge, mid = f3r_body(prob, mixed, m2, m3, sweeps, reg)
    return dict(solver=FGMRESSolver(ops[0], tol=TOL, restart=30, maxiter=1500,
                                    preconditioner=bridge(F64, mid)), reg=reg, tallies={}, guards=[])


def apex(prob, mixed=True, m2=10, m3=5, sweeps=2):
    reg: Dict = {}
    ops, _, mid = f3r_body(prob, mixed, m2, m3, sweeps, reg)
    return dict(solver=_adapter(ops[0], mid, AdapterConfig(J=12, tau=TOL, scaling="pow2", stag_h=3)),
                reg=reg, tallies={}, guards=[])


def gmres64(prob):
    b = I.build_gmres64_jacobi(prob, tol=TOL, restart=30, maxiter=1500)
    return dict(solver=b.solver, reg=b.registry, tallies={}, guards=[])


def solve(m, b):
    reset_counts(m["reg"])
    for t in m["tallies"].values():
        t.its = []
    for g in m["guards"]:
        g.reset()
    LOG.update(tests=0, violations=0)
    return m["solver"].solve(b)


def rejected(res):
    n = sum(1 for a in getattr(res, "accepted", []) or [] if a is False)
    return n + sum(rejected(c) for c in getattr(res, "child_results", []) or [])


def product_times(dev, grids=(32, 48, 64, 96, 128), reps=30, batch=40):
    """Time of one CSR product per storage format, in microseconds."""
    out = []
    for g in grids:
        prob = sparse_problem("convdiff", g, dev, w=20.0, seed=400 + g)
        ops = {t: I._sparse_op(prob, t, {}) for t in (F64, F32, F16)}
        xs = {t: prob.x_star.to(t) for t in ops}
        us = {t: [] for t in ops}
        for i in range(reps + 5):
            for t, op in ops.items():
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(batch):
                    op.apply(xs[t])
                torch.cuda.synchronize()
                if i >= 5:
                    us[t].append((time.perf_counter() - t0) / batch * 1e6)
        out.append(dict(problem=prob.name, n=prob.n, product_us={str(t)[6:]: _quantiles(v) for t, v in us.items()}))
        print(f"  {prob.name}: " + "  ".join(f"{str(t)[6:]} {st.median(v):.0f} us" for t, v in us.items()), flush=True)
        del prob, ops, xs
        torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", action="store_true")
    ap.add_argument("--cases", default="32:2,32:20,32:100,48:20")
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--main", action="store_true", help="skip the logged and fixed variants")
    ap.add_argument("--products", action="store_true", help="time single matrix products and stop")
    ap.add_argument("--out", default="matched_controls.json")
    a = ap.parse_args()
    dev = torch.device("cuda")
    if a.products:
        save_results(os.path.join(results_dir(), "product_times.json"), "product_times", product_times(dev))
        return
    records = []
    for case in a.cases.split(","):
        g, w = case.split(":")
        prob = sparse_problem("convdiff", int(g), dev, w=float(w), seed=400 + int(g))
        b = prob.b64
        probe = cascade(prob)
        solve(probe, b)
        fixed = tuple(max(1, round(st.mean(probe["tallies"][k].its))) for k in ("mid", "leaf"))
        spread = {k: (min(t.its), st.mean(t.its), max(t.its)) for k, t in probe["tallies"].items()}
        M = {
            "gmres64": gmres64(prob),
            "cascade mixed": cascade(prob),
            "cascade fp64": cascade(prob, mixed=False),
            "cascade mixed logged": cascade(prob, logged=True),
            "cascade fp64 logged": cascade(prob, mixed=False, logged=True),
            "cascade mixed fixed": cascade(prob, fixed=fixed),
            "cascade fp64 fixed": cascade(prob, mixed=False, fixed=fixed),
            "f3r mixed": f3r(prob), "f3r fp64": f3r(prob, mixed=False),
            "apex mixed": apex(prob), "apex fp64": apex(prob, mixed=False),
        }
        if a.main:
            M = {k: m for k, m in M.items() if "logged" not in k and "fixed" not in k}
        print(f"\n{prob.name}: fixed counts (mid, leaf) = {fixed}, observed min/mean/max {spread}", flush=True)
        times = {k: [] for k in M}
        info = {}
        for k, m in M.items():
            for _ in range(0 if a.counts else a.warmup):
                solve(m, b)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            m0 = torch.cuda.memory_allocated()
            r = solve(m, b)
            torch.cuda.synchronize()
            rr = float(_residual_fp64(prob, r.correction, b) / torch.linalg.vector_norm(b))
            info[k] = dict(method=k, problem=prob.name, n=prob.n, w=float(w), status=r.status.value,
                           converged=rr <= TOL, rel_residual=rr, outer_iterations=int(r.iterations),
                           forward_error=float(torch.linalg.vector_norm(r.correction - prob.x_star)
                                               / torch.linalg.vector_norm(prob.x_star)),
                           matvecs={p: v["matvec"] for p, v in m["reg"].items()},
                           inner_its={t: [len(v.its), sum(v.its)] for t, v in m["tallies"].items()},
                           logged_tests=LOG["tests"], logged_violations=LOG["violations"],
                           guard_substitutions=sum(x.substitutions for x in m["guards"]),
                           peak_MiB=(torch.cuda.max_memory_allocated() - m0) / 2 ** 20,
                           fixed_counts=fixed if "fixed" in k else None)
        for i in range(0 if a.counts else a.reps):
            ks = list(M) if i % 2 == 0 else list(M)[::-1]
            for k in ks:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                solve(M[k], b)
                torch.cuda.synchronize()
                times[k].append((time.perf_counter() - t0) * 1e3)
        del probe, M
        torch.cuda.empty_cache()
        for k, x in info.items():
            if times[k]:
                x["solve_ms"] = _quantiles(times[k])
                x["solve_ms_all"] = times[k]
            records.append(x)
            t = f"{x['solve_ms']['median']:7.1f} ms [{x['solve_ms']['q1']:.0f}, {x['solve_ms']['q3']:.0f}]" if times[k] else ""
            print(f"  {k:22s} {'ok ' if x['converged'] else 'DNC'} {x['status']:9s} outer {x['outer_iterations']:3d} rr {x['rel_residual']:.1e} "
                  f"fe {x['forward_error']:.1e} mv {x['matvecs']} its {x['inner_its']} viol {x['logged_violations']}/{x['logged_tests']} "
                  f"zero {x['guard_substitutions']} mem {x['peak_MiB']:.1f} {t}", flush=True)
    if not a.counts:
        save_results(os.path.join(results_dir(), a.out), "matched_controls", records,
                     extra={"warmup": a.warmup, "reps": a.reps})


if __name__ == "__main__":
    main()
