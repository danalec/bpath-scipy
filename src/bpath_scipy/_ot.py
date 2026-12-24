"""Geodesic Laguerre / Power Diagrams and Semi-Discrete Optimal Transport via bpath."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from ._convert import (
    BPathCSGraph,
    _build_bpath_csr,
    _compile_graph,
    _normalize_to_csr,
    _transpose_csr,
)
from ._solver import _get_ws, _normalize_indices, _u32_to_scipy_i32_inplace


@dataclass(frozen=True)
class PowerDiagramResult:
    """Geodesic Laguerre / Power Diagram ``min_j (d_G(s_j, v) - weights[j])``."""

    values: np.ndarray
    site_indices: np.ndarray
    site_nodes: np.ndarray
    predecessors: np.ndarray
    cell_masses: np.ndarray


@dataclass(frozen=True)
class SemidiscreteOTResult:
    """Solution of Kantorovich-Laguerre Semi-Discrete Optimal Transport on a graph."""

    transport_cost: float
    potentials: np.ndarray
    cell_masses: np.ndarray
    site_indices: np.ndarray
    converged: bool
    iterations: int
    max_mass_error: float


def geodesic_power_diagram(
    csgraph,
    sites,
    weights=None,
    *,
    source_mass=None,
    directed: bool = False,
    unweighted: bool = False,
    limit: float = np.inf,
    cache: bool = False,
) -> PowerDiagramResult:
    """Compute a linear-time Geodesic Laguerre / Power Diagram using signed potentials.

    Assigns every vertex ``v`` to ``argmin_j (d_G(sites[j], v) - weights[j])`` in one
    single ``bpath`` pass (via ``seed_d = -weights``), optionally aggregating
    ``source_mass`` per Laguerre cell.
    """
    compiled = _compile_graph(csgraph, directed=directed, unweighted=unweighted, use_cache=cache)
    if compiled.has_negative:
        raise ValueError("geodesic_power_diagram requires non-negative edge weights")

    n = compiled.num_nodes
    assert compiled.graph is not None
    site_u32, _, _ = _normalize_indices(sites, n)
    k = int(site_u32.size)
    if k == 0:
        raise ValueError("sites must be non-empty")
    if np.unique(site_u32).size != k:
        raise ValueError("sites must contain distinct vertex indices")

    if weights is None:
        w_arr = np.zeros(k, dtype=np.float64)
    else:
        w_arr = np.asarray(weights, dtype=np.float64).ravel()
        if w_arr.size != k:
            raise ValueError(f"weights length ({w_arr.size}) must match sites ({k})")
        if not bool(np.all(np.isfinite(w_arr))):
            raise ValueError("weights must be finite")

    if source_mass is None:
        mu = np.full(n, 1.0 / float(max(1, n)), dtype=np.float64)
    else:
        mu = np.asarray(source_mass, dtype=np.float64).ravel()
        if mu.size != n:
            raise ValueError(f"source_mass length ({mu.size}) must equal num_nodes ({n})")

    dist = np.empty(n, dtype=np.float64)
    pr_u32 = np.empty(n, dtype=np.uint32)
    rt_u32 = np.empty(n, dtype=np.uint32)
    compiled.graph.solve(
        site_u32,
        seed_d=np.ascontiguousarray(-w_arr, dtype=np.float64),
        budget=float(limit),
        d_out=dist,
        pr_out=pr_u32,
        root_out=rt_u32,
        return_pred=True,
        return_root=True,
        workspace=_get_ws(None),
        as_numpy=True,
    )
    preds = _u32_to_scipy_i32_inplace(pr_u32)
    roots = _u32_to_scipy_i32_inplace(rt_u32)

    # Map root vertex IDs -> site index j in 0..k-1 (unreachable -> -1).
    node_to_site = np.full(n, -1, dtype=np.int32)
    node_to_site[site_u32.astype(np.intp)] = np.arange(k, dtype=np.int32)
    reach = np.isfinite(dist) & (roots >= 0)
    site_idx = np.full(n, -1, dtype=np.int32)
    site_idx[reach] = node_to_site[roots[reach]]

    masses = np.bincount(site_idx[reach], weights=mu[reach], minlength=k).astype(
        np.float64, copy=False
    )
    return PowerDiagramResult(
        values=dist,
        site_indices=site_idx,
        site_nodes=roots,
        predecessors=preds,
        cell_masses=masses,
    )


def semidiscrete_ot_potentials(
    csgraph,
    source_mass,
    target_sites,
    target_mass,
    *,
    directed: bool = False,
    unweighted: bool = False,
    reg: float = 0.0,
    max_iter: int = 150,
    tol: float = 1e-6,
) -> SemidiscreteOTResult:
    """Solve Kantorovich-Laguerre Semi-Discrete Optimal Transport on a sparse graph.

    Maximizes the concave Kantorovich dual over ``psi in R^K`` (with ``psi[0] = 0``):

        Phi(psi) = sum_{v in V} mu[v] * min_j (c(v, s_j) - psi[j]) + sum_j nu[j] * psi[j]

    using ``L-BFGS-B``, where every function and subgradient evaluation
    ``d Phi / d psi_j = nu[j] - mass(Laguerre_j(psi))`` executes in a **single**
    linear-time ``bpath`` pass with zero ``(N, N)`` matrix allocation.
    """
    if reg < 0.0:
        raise ValueError("reg must be >= 0")

    # c(v, s_j) is the shortest-path cost FROM source vertex v TO target site s_j.
    # Seeding bpath at target_sites computes d(s_j -> v), which equals d(v -> s_j) on
    # undirected graphs and requires transposing G once when directed=True.
    if directed:
        raw_src = csgraph._csr_source if isinstance(csgraph, BPathCSGraph) else csgraph
        csr_fwd, has_neg = _normalize_to_csr(raw_src, directed=True, unweighted=unweighted)
        if has_neg:
            raise ValueError("semidiscrete_ot_potentials requires non-negative edge weights")
        graph = _build_bpath_csr(_transpose_csr(csr_fwd), directed=True, unweighted=unweighted)
        n = int(csr_fwd.shape[0])
    else:
        compiled = _compile_graph(csgraph, directed=False, unweighted=unweighted, use_cache=False)
        if compiled.has_negative:
            raise ValueError("semidiscrete_ot_potentials requires non-negative edge weights")
        assert compiled.graph is not None
        graph = compiled.graph
        n = compiled.num_nodes

    mu = np.asarray(source_mass, dtype=np.float64).ravel()
    if mu.size != n:
        raise ValueError(f"source_mass length ({mu.size}) must equal num_nodes ({n})")
    if np.any(mu < 0.0) or float(np.sum(mu)) <= 0.0:
        raise ValueError("source_mass must be non-negative with positive total mass")

    site_u32, _, _ = _normalize_indices(target_sites, n)
    k = int(site_u32.size)
    if k == 0:
        raise ValueError("target_sites must be non-empty")
    if np.unique(site_u32).size != k:
        raise ValueError("target_sites must contain distinct vertex indices")

    nu = np.asarray(target_mass, dtype=np.float64).ravel()
    if nu.size != k:
        raise ValueError(f"target_mass length ({nu.size}) must match target_sites ({k})")
    if np.any(nu < 0.0) or float(np.sum(nu)) <= 0.0:
        raise ValueError("target_mass must be non-negative with positive total mass")

    sum_mu = float(np.sum(mu))
    sum_nu = float(np.sum(nu))
    if not np.isclose(sum_mu, sum_nu, rtol=1e-7, atol=1e-9):
        raise ValueError(
            f"Total source_mass ({sum_mu:.8g}) must equal total target_mass ({sum_nu:.8g})"
        )

    if k == 1:
        ws = _get_ws(None)
        dist = np.empty(n, dtype=np.float64)
        graph.solve(site_u32, d_out=dist, workspace=ws, as_numpy=True)
        if bool(np.any((mu > 0.0) & (~np.isfinite(dist)))):
            raise ValueError("Positive source_mass lies in a component disconnected from targets")
        cost = float(np.sum(mu[mu > 0.0] * dist[mu > 0.0]))
        return SemidiscreteOTResult(
            transport_cost=cost,
            potentials=np.zeros(1, dtype=np.float64),
            cell_masses=np.array([sum_mu], dtype=np.float64),
            site_indices=np.zeros(n, dtype=np.int32),
            converged=True,
            iterations=0,
            max_mass_error=0.0,
        )

    ws = _get_ws(None)
    dist_buf = np.empty(n, dtype=np.float64)
    rt_u32 = np.empty(n, dtype=np.uint32)
    node_to_site = np.full(n, -1, dtype=np.int32)
    node_to_site[site_u32.astype(np.intp)] = np.arange(k, dtype=np.int32)
    pos_mu = mu > 0.0

    best_phi = -float("inf")
    best_psi = np.zeros(k, dtype=np.float64)
    best_masses = np.zeros(k, dtype=np.float64)
    best_owners = np.full(n, -1, dtype=np.int32)

    def _eval_dual(psi_free: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        nonlocal best_phi, best_psi, best_masses, best_owners
        psi = np.empty(k, dtype=np.float64)
        psi[0] = 0.0
        psi[1:] = psi_free
        graph.solve(
            site_u32,
            seed_d=np.ascontiguousarray(-psi, dtype=np.float64),
            d_out=dist_buf,
            root_out=rt_u32,
            return_root=True,
            workspace=ws,
            as_numpy=True,
        )
        if bool(np.any(pos_mu & (~np.isfinite(dist_buf)))):
            raise ValueError("Positive source_mass lies in a component disconnected from targets")

        roots_i32 = rt_u32.view(np.int32)
        reach = np.isfinite(dist_buf) & (roots_i32 >= 0)
        owners = np.full(n, -1, dtype=np.int32)
        owners[reach] = node_to_site[roots_i32[reach]]
        masses = np.bincount(owners[pos_mu], weights=mu[pos_mu], minlength=k).astype(
            np.float64, copy=False
        )
        pure_phi = float(np.dot(mu[pos_mu], dist_buf[pos_mu]) + np.dot(nu, psi))
        if pure_phi > best_phi:
            best_phi = pure_phi
            best_psi = psi.copy()
            best_masses = masses.copy()
            best_owners = owners.copy()

        phi = pure_phi - (0.5 * reg * float(np.dot(psi, psi)) if reg > 0.0 else 0.0)
        grad_full = masses - nu + (reg * psi if reg > 0.0 else 0.0)
        return -phi, grad_full[1:], masses, owners

    def _obj_and_grad(psi_free: np.ndarray) -> tuple[float, np.ndarray]:
        neg_phi, grad_free, _, _ = _eval_dual(psi_free)
        return neg_phi, grad_free

    res = minimize(
        _obj_and_grad,
        x0=np.zeros(k - 1, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": int(max_iter), "gtol": float(tol), "ftol": 1e-14},
    )

    total_iters = int(res.nit)
    err = float(np.max(np.abs(best_masses - nu)))

    # Nonsmooth piecewise-affine refinement when discrete mass splits across cell boundaries.
    if reg == 0.0 and err > tol:
        x_cur = best_psi[1:].copy()
        char_scale = max(1e-6, abs(best_phi) / sum_mu)
        sub_steps = max(40, int(max_iter))
        for step in range(sub_steps):
            _, g_free, _, _ = _eval_dual(x_cur)
            gnorm = float(np.linalg.norm(g_free))
            if gnorm <= tol:
                break
            lr = char_scale / (np.sqrt(float(step + 1)) * gnorm)
            x_cur = x_cur - lr * g_free
            total_iters += 1
        err = float(np.max(np.abs(best_masses - nu)))

    return SemidiscreteOTResult(
        transport_cost=best_phi,
        potentials=best_psi,
        cell_masses=best_masses,
        site_indices=best_owners,
        converged=bool(res.success or err <= max(tol, 1.0 / float(max(1, n)))),
        iterations=total_iters,
        max_mass_error=err,
    )


__all__ = [
    "PowerDiagramResult",
    "SemidiscreteOTResult",
    "geodesic_power_diagram",
    "semidiscrete_ot_potentials",
]
