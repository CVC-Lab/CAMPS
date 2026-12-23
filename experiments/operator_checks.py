"""Two small checks of what a passed residual test says.

--approx  A second-kind boundary integral system on a sphere, solved with a
          block low-rank approximation of the matrix. The root's test uses the
          approximation. Compares the residual of the exact matrix with the bound
          rho/(1-gamma) + e_r + d_A + d_b.
--darcy   Mixed (flux and pressure) Darcy flow on a square with uneven
          permeability. Reports flux error, pressure error, and local mass
          balance next to the residual of the whole system.

Usage: python -m experiments.operator_checks [--approx] [--darcy]
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from camps import AdapterConfig, CampsAdapter
from camps.base_solvers import DenseLUSolver
from camps.operators import DenseOperator

from .harness import save_results
from .paths import results_dir

F64, F32 = torch.float64, torch.float32
nrm = lambda v: float(torch.linalg.vector_norm(v))


def direct(A, b, tau=1e-10, **k):
    child = DenseLUSolver(DenseOperator(A.to(F32)), pivot_tol=0.0)
    op = DenseOperator(A, **k)
    return CampsAdapter(op, child, AdapterConfig(J=60, tau=tau, scaling="pow2", stag_h=3)).solve(b)


def sphere_system(n, dev):
    """-I/2 + double layer of the interior Dirichlet problem on the unit sphere."""
    i = np.arange(n) + 0.5
    ph, th = np.arccos(1 - 2 * i / n), np.pi * (1 + 5 ** 0.5) * i
    P = np.c_[np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)]
    P = P[np.lexsort((np.arctan2(P[:, 1], P[:, 0]) // (np.pi / 4), P[:, 2] > 0))]
    X = torch.tensor(P, device=dev)
    dist = torch.cdist(X, X, compute_mode="donot_use_mm_for_euclid_dist")
    dist.fill_diagonal_(1.0)
    K = -1.0 / (8 * np.pi * dist) * (4 * np.pi / n)            # (y-x).n(y)/(4 pi r^3) = 1/(8 pi r) on the sphere
    K.fill_diagonal_(0.0)
    K.diagonal().copy_(-0.5 - K.sum(1))                        # constants: K 1 = -1/2
    return K - 0.5 * torch.eye(n, dtype=F64, device=dev), X


def norm2(E):
    return float(torch.linalg.eigvalsh(E.T @ E)[-1].clamp_min(0).sqrt())


def block_low_rank(A, X, ranks, blocks=16):
    """One approximation per rank: far blocks truncated, near blocks kept."""
    out = {r: A.clone() for r in ranks}
    cut = np.linspace(0, A.shape[0], blocks + 1).astype(int)
    ctr = [X[a:b].mean(0) for a, b in zip(cut, cut[1:])]
    rad = [float((X[a:b] - c).norm(dim=1).max()) for (a, b), c in zip(zip(cut, cut[1:]), ctr)]
    far = 0
    for i in range(blocks):
        for j in range(blocks):
            if i != j and float((ctr[i] - ctr[j]).norm()) > 0.9 * (rad[i] + rad[j]):
                s = (slice(cut[i], cut[i + 1]), slice(cut[j], cut[j + 1]))
                U, S, V = torch.linalg.svd(A[s], full_matrices=False)
                for r in ranks:
                    out[r][s] = (U[:, :r] * S[:r]) @ V[:r]
                far += 1
    return out, far


def approx(dev, n=2048):
    A, X = sphere_system(n, dev)
    b = X[:, 0] * X[:, 1] + 0.3 * X[:, 2]
    u, out = 2.0 ** -53, []
    gam = (n + 1) * u / (1 - (n + 1) * u)
    ref = torch.linalg.solve(A, b)
    versions, far = block_low_rank(A, X, (2, 4, 6, 8, 12, 16))
    for rank, At in versions.items():
        r = direct(At, b)
        x = r.correction
        dA = norm2(At - A) * nrm(x)
        er = gam * nrm(b.abs() + At.abs() @ x.abs())
        rho = float(r.final_residual)
        out.append(dict(rank=rank, far_blocks=far, status=r.status.value, attempts=len(r.accepted),
                        root_rel=rho / nrm(b), target_rel=nrm(b - A @ x) / nrm(b),
                        bound_rel=(rho / (1 - gam) + er + dA) / nrm(b), error=nrm(x - ref) / nrm(ref)))
        print("  approx", {k: (v if not isinstance(v, float) else f"{v:.2e}") for k, v in out[-1].items()}, flush=True)
    return dict(n=n, kappa=norm2(A) * norm2(torch.linalg.inv(A)), rows=out)


def darcy_matrix(g, contrast, seed, dev):
    """Lowest-order mixed method with a lumped flux mass matrix, unknowns (flux, pressure).

    Dirichlet pressure on the left and right, no flow on the top and bottom."""
    rng = np.random.default_rng(seed)
    x = (np.arange(g) + 0.5) / g
    X, Y = np.meshgrid(x, x, indexing="ij")
    f = sum(rng.normal() * np.cos(np.pi * a * X + rng.uniform(0, 6)) * np.cos(np.pi * b * Y + rng.uniform(0, 6))
            for a in range(1, 5) for b in range(1, 5))
    k = 10.0 ** (contrast * (f - f.min()) / (f.max() - f.min()) - contrast / 2)
    h, cell = 1.0 / g, np.arange(g * g).reshape(g, g)
    faces = []                                                   # (left cell, right cell, resistance)
    for j in range(g):
        faces.append((-1, cell[0, j], 0.5 / k[0, j]))
        faces += [(cell[i, j], cell[i + 1, j], 0.5 / k[i, j] + 0.5 / k[i + 1, j]) for i in range(g - 1)]
        faces.append((cell[-1, j], -1, 0.5 / k[-1, j]))
    for i in range(g):
        faces += [(cell[i, j], cell[i, j + 1], 0.5 / k[i, j] + 0.5 / k[i, j + 1]) for j in range(g - 1)]
    m, n = len(faces), g * g
    A = np.zeros((m + n, m + n))
    for q, (a, b, r) in enumerate(faces):
        A[q, q] = r                                              # q_f r + p_right - p_left = 0
        if a >= 0:
            A[q, m + a] = A[m + a, q] = -1.0                     # minus the outflow of cell a
        if b >= 0:
            A[q, m + b] = A[m + b, q] = 1.0
    rhs = np.zeros(m + n)
    rhs[m:] = -h * h * (1 + np.sin(2 * np.pi * X) * np.cos(np.pi * Y)).ravel()
    for q, (a, b, r) in enumerate(faces):
        if a < 0:
            rhs[q] = 1.0                                         # pressure 1 on the left
    return torch.tensor(A, device=dev), torch.tensor(rhs, device=dev), m


def darcy(dev, g=32):
    out = []
    for contrast in (0, 2, 4, 6):
        for seed in (1, 2, 3) if contrast else (1,):
            A, b, m = darcy_matrix(g, contrast, seed, dev)
            lu = torch.linalg.lu_factor(A)
            ref = torch.linalg.lu_solve(*lu, b.unsqueeze(1)).squeeze(1)
            for _ in range(3):
                ref = ref + torch.linalg.lu_solve(*lu, (b - A @ ref).unsqueeze(1)).squeeze(1)
            for tau in (1e-4, 1e-10):
                r = direct(A, b, tau, symmetric=True, positive_definite=False)
                x, res = r.correction, b - A @ r.correction
                out.append(dict(contrast=contrast, seed=seed, tau=tau, status=r.status.value, attempts=len(r.accepted),
                                rel_res=nrm(res) / nrm(b), flux_res=nrm(res[:m]) / nrm(b[:m]),
                                balance=float((res[m:].abs() / b[m:].abs().mean()).max()),
                                flux_error=nrm(x[:m] - ref[:m]) / nrm(ref[:m]),
                                pressure_error=nrm(x[m:] - ref[m:]) / nrm(ref[m:])))
                print("  darcy", {k: (v if not isinstance(v, float) else f"{v:.1e}") for k, v in out[-1].items()}, flush=True)
    try:
        CampsAdapter(DenseOperator(A, symmetric=True, positive_definite=False), DenseLUSolver(DenseOperator(A.to(F32))),
                     AdapterConfig(acceptance="energy"))
        refused = False
    except TypeError:
        refused = True
    return dict(flux_unknowns=m, pressure_unknowns=g * g, energy_test_refused=refused, rows=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--approx", action="store_true")
    ap.add_argument("--darcy", action="store_true")
    a = ap.parse_args()
    from camps.diagnostics import configure_backend
    configure_backend()
    dev = torch.device("cuda")
    if a.approx:
        save_results(os.path.join(results_dir(), "approx_operator.json"), "approx_operator", approx(dev))
    if a.darcy:
        save_results(os.path.join(results_dir(), "darcy_mixed.json"), "darcy_mixed", darcy(dev))


if __name__ == "__main__":
    main()
