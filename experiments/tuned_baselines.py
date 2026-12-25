"""Nested trees against FP64 GMRES with a tuned restart length, on grids up to 256^3.

Every solver here stores each Krylov vector contiguously (``contiguous_basis``).
GMRES runs with several restart lengths on every problem, and the fastest one is
the baseline. The trees keep the budgets of the paper, and CAMPS-Apex also runs
with three Richardson sweeps instead of two.

  --small       the four convection-diffusion problems of the paper
  --large       64^3, 96^3, and 128^3 with w = 20
  --huge        256^3 with w = 20 (needs about 10 GiB of GPU memory)
  --transport   the uneven transport problems of transport_drift.py
  --restart-one restart lengths 1 to 3 on the convection-diffusion problems up to 128^3
  --f3r-memory  peak memory of F3R against the restart length of its outer FGMRES

Methods are timed in alternating order. Every solution is checked with an
independent FP64 residual.
"""
from __future__ import annotations

import argparse
import os
import time

import torch

from camps.fgmres import FGMRESSolver
from camps.gmres import GMRESSolver

from . import instances as I
from . import matched_controls as M
from . import transport_drift as T
from .harness import _quantiles, run_method, save_results
from .matrices import Problem, _manufactured_rhs, sparse_problem
from .paths import results_dir

F64, F32, F16 = torch.float64, torch.float32, torch.float16
TOL = 1e-10


def convdiff_on_gpu(g, w, dev):
    """The matrix and right-hand side of ``sparse_problem``, assembled on the GPU."""
    n = g ** 3
    i = torch.arange(n, device=dev)
    z, y, x = i % g, (i // g) % g, i // (g * g)
    masks = [x > 0, y > 0, z > 0, torch.ones_like(i, dtype=torch.bool), z < g - 1, y < g - 1, x < g - 1]
    del x, y, z
    crow = torch.zeros(n + 1, dtype=torch.int64, device=dev)
    for m in masks:
        crow[1:] += m
    crow = torch.cumsum(crow, 0)
    col = torch.empty(int(crow[-1]), dtype=torch.int64, device=dev)
    val = torch.empty(int(crow[-1]), dtype=F64, device=dev)
    pos = crow[:-1].clone()
    for m, o, c in zip(masks, (-g * g, -g, -1, 0, 1, g, g * g), (-1., -1., -1. - w, 6. + w, -1., -1., -1.)):
        r = i[m]
        p = pos[r]
        col[p], val[p] = r + o, c
        pos[r] += 1
    del masks, pos, r, p, i
    torch.cuda.empty_cache()
    A = torch.sparse_csr_tensor(crow, col, val, size=(n, n))
    b, xs = _manufactured_rhs(lambda v: A @ v, n, dev, 400 + g + 1)
    p = Problem(name=f"convdiff3d-g{g}-w{w:g}", kind="sparse", n=n, A64=None, b64=b, x_star=xs, device=dev,
                meta=dict(grid=g, wind=w, spd=False, nnz=int(val.numel())))
    p._cache.update(crow=crow, col=col)
    for t in (F64, F32, F16):
        p._cache[("csr", t)] = (crow, col, val.to(t), torch.full((n,), 6. + w, dtype=t, device=dev))
    return p


def trees(p, restarts, root_restart=30):
    """Builders of all methods. Each solve builds its solver afresh, outside the timed
    part, because a solver keeps its last result in GPU memory."""
    m = {f"gmres64 r{r}": (lambda r=r: I.build_gmres64_jacobi(p, tol=TOL, restart=r, maxiter=5000).solver) for r in restarts}
    m["cascade"] = lambda: I.build_camps_sparse_hierarchy(p, tol=TOL, restart=root_restart, maxiter=1500, half_dtype=F16).solver
    m["f3r"] = lambda: I.build_f3r(p, tol=TOL, restart=5, maxiter=1500, m2=10, m3=5, sweeps=2).solver
    m["apex"] = lambda: I.build_camps_ir_f3r_body(p, tol=TOL, ir_max=60).solver
    m["apex 3 sweeps"] = lambda: I.build_camps_ir_f3r_body(p, tol=TOL, ir_max=60, sweeps=3).solver
    return m


def compare(p, methods, reps, warmup, extra=()):
    """Time all methods in alternating order. ``extra`` holds (name, build, before) run at the end."""
    b, bn = p.b64, torch.linalg.vector_norm(p.b64)
    A = torch.sparse_csr_tensor(*p._cache[("csr", F64)][:3], size=(p.n, p.n))
    rec = {}

    def one(k, build, keep):
        s = build()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        m0 = torch.cuda.memory_allocated()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        r = s.solve(b)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1e3
        if keep:
            q = rec.setdefault(k, dict(method=k, problem=p.name, n=p.n, solve_ms_all=[], rel_residual=0.0))
            q["solve_ms_all"].append(ms)
            q["rel_residual"] = max(q["rel_residual"], float(torch.linalg.vector_norm(b - A @ r.correction) / bn))
            q["outer_iterations"] = int(r.iterations)
            q["peak_MiB"] = (torch.cuda.max_memory_allocated() - m0) / 2 ** 20

    for i in range(warmup + reps):
        for k in (list(methods) if i % 2 else list(methods)[::-1]):
            one(k, methods[k], i >= warmup)
    for name, build, before in extra:
        before()
        for i in range(1 + reps):
            one(name, build, i > 0)
    for q in rec.values():
        q["solve_ms"], q["converged"] = _quantiles(q["solve_ms_all"]), q["rel_residual"] <= TOL
        s = q["solve_ms"]
        print(f"  {p.name:22s} {q['method']:14s} {'ok ' if q['converged'] else 'DNC'} {s['median']:8.1f} ms "
              f"[{s['q1']:.0f}, {s['q3']:.0f}] outer {q['outer_iterations']:4d} rr {q['rel_residual']:.1e} "
              f"peak {q['peak_MiB']:.0f} MiB", flush=True)
    return list(rec.values())


def main():
    ap = argparse.ArgumentParser()
    for f in ("small", "large", "huge", "transport", "restart-one", "f3r-memory"):
        ap.add_argument("--" + f, action="store_true")
    a = ap.parse_args()
    from camps.diagnostics import configure_backend
    configure_backend()
    torch.sparse.check_sparse_tensor_invariants.disable()
    dev = torch.device("cuda")
    save = lambda name, rec, **e: save_results(os.path.join(results_dir(), name + ".json"), name, rec, extra=e)
    if a.f3r_memory:                                # in the row layout of the other tables
        rec = []
        for kind, sweeps in (("poisson", 2), ("convdiff", 4)):
            p = sparse_problem(kind, 48, dev, w=20.0, seed=648)
            runs = [(I.build_f3r, dict(restart=r, sweeps=sweeps)) for r in (30, 10, 5, 3)]
            for f, kw in runs + [(I.build_camps_ir_f3r_body, dict(sweeps=2))]:
                q = run_method(p, f, tol=TOL, warmup=3, reps=10, maxiter=1500, m2=10, m3=5, **kw)
                rec.append(dict(q, outer_restart=kw.get("restart")))
                print(f"  {p.name} {q['method'][:24]} restart {kw.get('restart')} outer {q['outer_iterations']} ok {q['converged']} "
                      f"{q['solve_ms']['median']:.0f} ms peak {q['memory']['measured_solve_peak_MiB']:.1f} MiB", flush=True)
        save("f3r_memory", rec)
    GMRESSolver.contiguous_basis = FGMRESSolver.contiguous_basis = True
    R = (2, 3, 5, 10, 20, 30)
    if a.small:
        rec = []
        for g, w in ((32, 2.0), (32, 20.0), (32, 100.0), (48, 20.0)):
            p = convdiff_on_gpu(g, w, dev)
            rec += compare(p, trees(p, R), 10, 3)
        save("tuned_small", rec, warmup=3, reps=10)
    if a.large:
        rec = []
        for g in (64, 96, 128):
            p = convdiff_on_gpu(g, 20.0, dev)
            fp64 = ("apex fp64", lambda: M.apex(p, mixed=False)["solver"], lambda: None)
            rec += compare(p, trees(p, R), 7, 2, [fp64])
        save("tuned_large", rec, warmup=2, reps=7)
    if a.restart_one:
        rec = []
        for g, w in ((32, 2.0), (32, 20.0), (32, 100.0), (48, 20.0), (64, 20.0), (96, 20.0), (128, 20.0)):
            p = convdiff_on_gpu(g, w, dev)
            rec += compare(p, {k: f for k, f in trees(p, (1, 2, 3)).items() if k.startswith("gmres64")}, 5, 1)
        save("tuned_restart_one", rec, warmup=1, reps=5)
    if a.huge:
        torch.cuda.set_per_process_memory_fraction(0.90)       # fail instead of paging to system memory
        p = convdiff_on_gpu(256, 20.0, dev)
        methods = trees(p, (2, 3, 5, 10), root_restart=3)      # the cascade needs two root iterations

        def drop():
            methods.clear()
            for t in (F32, F16):
                p._cache.pop(("csr", t))
            torch.cuda.empty_cache()
        rec = compare(p, methods, 3, 1, [("apex fp64", lambda: M.apex(p, mixed=False)["solver"], drop)])
        save("tuned_huge", rec, warmup=1, reps=3)
    if a.transport:
        rec = []
        for g in (48, 64, 96, 128):
            for seed in T.SEEDS:
                A, _ = T.transport_csr(g, 1e3, T.SPEED, 0.6, contrast=2.0, seed=seed)
                p = T.as_problem(A, f"transport-g{g}-s{seed}", dev, seed=700 + seed)
                rec += compare(p, trees(p, (3, 5, 10, 15, 20, 30)), 3, 1)
                del p
                torch.cuda.empty_cache()
        save("tuned_transport", rec, warmup=1, reps=3)


if __name__ == "__main__":
    main()
