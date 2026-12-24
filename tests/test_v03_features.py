"""Oracle tests for bpath-scipy v0.3 csgraph parity, iFUB, Brandes, LandmarkIsomap & OT."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.csgraph as csg
from scipy.optimize import linprog

import bpath_scipy


def _make_grid_csr(
    rows: int, cols: int, *, float_weights: bool = True, seed: int = 17
) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    n = rows * cols
    idx = np.arange(n, dtype=np.int32).reshape(rows, cols)
    u = np.concatenate(
        [idx[:, :-1].ravel(), idx[:, 1:].ravel(), idx[:-1, :].ravel(), idx[1:, :].ravel()]
    )
    v = np.concatenate(
        [idx[:, 1:].ravel(), idx[:, :-1].ravel(), idx[1:, :].ravel(), idx[:-1, :].ravel()]
    )
    w = (
        rng.uniform(0.25, 25.0, size=u.size)
        if float_weights
        else rng.integers(1, 30, size=u.size).astype(np.float64)
    )
    mat = sp.csr_matrix((w, (u, v)), shape=(n, n), dtype=np.float64)
    mat.sum_duplicates()
    return mat


def _reference_brandes(
    csr: sp.csr_matrix,
    *,
    directed: bool,
    normalized: bool,
    endpoints: bool,
) -> np.ndarray:
    """Textbook Brandes shortest-path betweenness oracle over dense SciPy distances."""
    n = csr.shape[0]
    d_all = csg.dijkstra(csr, directed=directed)
    coo = csr.tocoo()
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    best_e: dict[tuple[int, int], float] = {}
    for u, v, w in zip(coo.row.tolist(), coo.col.tolist(), coo.data.tolist(), strict=True):
        if u == v:
            continue
        if (u, v) not in best_e or w < best_e[(u, v)]:
            best_e[(u, v)] = float(w)
        if not directed and ((v, u) not in best_e or w < best_e[(v, u)]):
            best_e[(v, u)] = float(w)
    for (u, v), w in best_e.items():
        adj[u].append((v, w))

    bc = np.zeros(n, dtype=np.float64)
    for s in range(n):
        ds = d_all[s]
        reach = [v for v in range(n) if np.isfinite(ds[v])]
        reach.sort(key=lambda v: ds[v])
        if len(reach) <= 1:
            continue
        sigma = np.zeros(n, dtype=np.float64)
        delta = np.zeros(n, dtype=np.float64)
        preds: dict[int, list[int]] = {v: [] for v in reach}
        sigma[s] = 1.0
        for u in reach:
            for v, w in adj[u]:
                if np.isfinite(ds[v]) and abs(ds[u] + w - ds[v]) <= 1e-12 * max(1.0, ds[v]):
                    sigma[v] += sigma[u]
                    preds[v].append(u)
        if endpoints:
            bc[s] += float(len(reach) - 1)
        for w_node in reversed(reach):
            if sigma[w_node] > 0.0:
                coeff = (1.0 + delta[w_node]) / sigma[w_node]
                for v_p in preds[w_node]:
                    delta[v_p] += sigma[v_p] * coeff
            if w_node != s:
                bc[w_node] += delta[w_node] + (1.0 if endpoints else 0.0)

    if normalized:
        denom = (n * (n - 1)) if endpoints else ((n - 1) * (n - 2))
        return bc / float(denom) if denom > 0 else np.zeros(n)
    if not directed:
        bc *= 0.5
    return bc


def test_direct_compact_only_and_multithreaded_compact_dijkstra():
    g64 = _make_grid_csr(16, 16, float_weights=True, seed=5)
    g32 = sp.csr_array(g64, dtype=np.float32)

    bg_c = bpath_scipy.BPathCSGraph.from_compact(g32, directed=True)
    assert bg_c.is_compact_only
    assert bg_c.num_nodes == 256
    assert bg_c.num_arcs == g32.nnz
    assert bg_c.compact_memory_bytes > 0

    ref_all = csg.dijkstra(g64)
    # Scalar, legacy index=, 1D, 2D, min_only, and multi-threaded all-pairs
    d_scalar = bpath_scipy.compact_dijkstra(bg_c, 0)
    d_legacy = bpath_scipy.compact_dijkstra(bg_c, index=0)
    np.testing.assert_array_equal(d_scalar, d_legacy)
    np.testing.assert_allclose(d_scalar, ref_all[0], rtol=1e-5, atol=1e-5)

    idx_2d = [[0, 17], [42, 255]]
    d_2d, p_2d = bpath_scipy.compact_dijkstra(bg_c, idx_2d, return_predecessors=True, workers=3)
    assert d_2d.shape == (2, 2, 256) and d_2d.dtype == np.float32
    assert p_2d.shape == (2, 2, 256) and p_2d.dtype == np.int32
    np.testing.assert_allclose(d_2d[0, 1], ref_all[17], rtol=1e-5, atol=1e-5)
    assert bg_c.is_compact_only  # still never allocated float64 CsrGraph!

    d_vor, p_vor, s_vor = bpath_scipy.compact_dijkstra(
        bg_c, [0, 255], min_only=True, return_predecessors=True
    )
    ref_vor = csg.dijkstra(g64, indices=[0, 255], min_only=True)
    np.testing.assert_allclose(d_vor, ref_vor, rtol=1e-5, atol=1e-5)
    assert p_vor.dtype == np.int32 and s_vor.dtype == np.int32

    iso_mt = bpath_scipy.compact_sparse_dijkstra(bg_c, [0, 128, 255], limit=15.0, workers=2)
    iso_1t = bpath_scipy.compact_sparse_dijkstra(bg_c, [0, 128, 255], limit=15.0, workers=1)
    np.testing.assert_array_equal(iso_mt.indptr, iso_1t.indptr)
    np.testing.assert_array_equal(iso_mt.indices, iso_1t.indices)
    np.testing.assert_allclose(iso_mt.data, iso_1t.data)


def test_bellman_ford_and_floyd_warshall_parity_and_fast_cycle_detection():
    # 1. Unreachable negative cycle: 0 -> 1 (2.5), 1 -> 2 (-1.0), disconnected 3 <-> 4 (-5.0)
    g_unreach = sp.csr_matrix(
        ([2.5, -1.0, -5.0, 1.0], ([0, 1, 3, 4], [1, 2, 4, 3])),
        shape=(5, 5),
        dtype=np.float64,
    )
    for idx in [0, [0], [0, 1], [[0, 1]]]:
        ref_d, ref_p = csg.bellman_ford(g_unreach, indices=idx, return_predecessors=True)
        got_d, got_p = bpath_scipy.bellman_ford(
            g_unreach, indices=idx, return_predecessors=True, workers=2
        )
        assert got_d.shape == ref_d.shape and got_p.shape == ref_p.shape
        np.testing.assert_allclose(got_d, ref_d, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(got_p, ref_p)

    # Reachable from source 3 (or indices=None) MUST raise NegativeCycleError
    with pytest.raises(bpath_scipy.NegativeCycleError):
        bpath_scipy.bellman_ford(g_unreach, indices=3)
    with pytest.raises(bpath_scipy.NegativeCycleError):
        bpath_scipy.bellman_ford(g_unreach, indices=[0, 3])
    with pytest.raises(bpath_scipy.NegativeCycleError):
        bpath_scipy.bellman_ford(g_unreach)
    with pytest.raises(bpath_scipy.NegativeCycleError):
        bpath_scipy.floyd_warshall(g_unreach)

    # 2. Signed cycle-free directed graph: bellman_ford, floyd_warshall, shortest_path & use_bpath
    rng = np.random.default_rng(888)
    n = 35
    pot = rng.uniform(-20.0, 20.0, size=n)
    u = rng.integers(0, n, size=140, dtype=np.int32)
    v = rng.integers(0, n, size=140, dtype=np.int32)
    keep = u != v
    u, v = u[keep], v[keep]
    best: dict[tuple[int, int], float] = {}
    for ui, vi, bw in zip(
        u.tolist(), v.tolist(), rng.uniform(0.5, 15.0, size=u.size).tolist(), strict=True
    ):
        wt = bw + pot[vi] - pot[ui]
        if (ui, vi) not in best or wt < best[(ui, vi)]:
            best[(ui, vi)] = wt
    g_signed = sp.csr_matrix(
        (list(best.values()), ([k[0] for k in best], [k[1] for k in best])),
        shape=(n, n),
        dtype=np.float64,
    )

    ref_fw, _ = csg.floyd_warshall(g_signed, return_predecessors=True)
    got_fw, got_fw_p = bpath_scipy.floyd_warshall(g_signed, return_predecessors=True, workers=2)
    np.testing.assert_allclose(got_fw, ref_fw, rtol=1e-11, atol=1e-11)
    assert got_fw_p.dtype == np.int32

    with bpath_scipy.use_bpath(workers=2, cache=True):
        np.testing.assert_allclose(
            csg.bellman_ford(g_signed, indices=[0, 5]), ref_fw[[0, 5]], rtol=1e-11, atol=1e-11
        )
        np.testing.assert_allclose(csg.floyd_warshall(g_signed), ref_fw, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(
            csg.shortest_path(g_signed, method="BF", indices=[1, 7]),
            ref_fw[[1, 7]],
            rtol=1e-11,
            atol=1e-11,
        )
        np.testing.assert_allclose(
            csg.shortest_path(g_signed, method="FW"), ref_fw, rtol=1e-11, atol=1e-11
        )

    # 3. Early Tarjan pointer-doubling cycle detection on a 5,000-node graph with a 3-cycle
    n_big = 5_000
    u_chain = np.arange(n_big - 1, dtype=np.int32)
    v_chain = np.arange(1, n_big, dtype=np.int32)
    w_chain = np.ones(n_big - 1, dtype=np.float64)
    u_all = np.concatenate([u_chain, [10, 11, 12]])
    v_all = np.concatenate([v_chain, [11, 12, 10]])
    w_all = np.concatenate([w_chain, [1.0, 1.0, -6.0]])
    g_big_cyc = sp.csr_matrix((w_all, (u_all, v_all)), shape=(n_big, n_big))
    t0 = time.perf_counter()
    with pytest.raises(bpath_scipy.NegativeCycleError):
        bpath_scipy.johnson(g_big_cyc, indices=0)
    assert (time.perf_counter() - t0) < 0.5  # Detected in 32 steps instead of 5,000!


def test_od_cost_matrix_and_time_dependent_batch():
    g = _make_grid_csr(20, 20, float_weights=False, seed=41)
    ref_all = csg.dijkstra(g)

    origins = [0, 55, 199, 399]
    dests = [10, 199, 250, 399, 10]
    od = bpath_scipy.od_cost_matrix(g, origins, dests, workers=2)
    assert od.shape == (4, 5)
    np.testing.assert_allclose(od, ref_all[np.ix_(origins, dests)])

    # Scalar & bounded limit & Bi-ALT landmark mode
    assert math.isclose(bpath_scipy.od_cost_matrix(g, 0, 399), ref_all[0, 399])
    od_lim = bpath_scipy.od_cost_matrix(g, origins, dests, limit=80.0, workers=2)
    expected_lim = np.where(
        ref_all[np.ix_(origins, dests)] <= 80.0, ref_all[np.ix_(origins, dests)], np.inf
    )
    np.testing.assert_allclose(od_lim, expected_lim)

    bg, lm = bpath_scipy.alt_landmarks(g, k=8)
    od_alt = bpath_scipy.od_cost_matrix(bg, origins, [10, 399], landmarks=lm, workers=2)
    np.testing.assert_allclose(od_alt, ref_all[np.ix_(origins, [10, 399])])

    # Multi-source per-row time_dependent_dijkstra (min_only=False)
    rush = bpath_scipy.PiecewiseLinearProfile([(0.0, 2.0), (8.0, 6.0), (20.0, 2.0)], period=24.0)
    td_rows, td_preds = bpath_scipy.time_dependent_dijkstra(
        g, [0, 50, 100], 8.0, rush, min_only=False, return_predecessors=True, workers=2
    )
    assert td_rows.shape == (3, 400) and td_preds.shape == (3, 400)
    for idx_i, src in enumerate([0, 50, 100]):
        single = bpath_scipy.time_dependent_dijkstra(g, [src], 8.0, rush, min_only=True)
        np.testing.assert_allclose(td_rows[idx_i], single)


def test_ifub_exact_graph_diameter_across_topologies():
    rng = np.random.default_rng(2027)
    # 1. Undirected continuous float64 grid (400 nodes)
    g_grid = _make_grid_csr(20, 20, float_weights=True, seed=91)
    d_exact = bpath_scipy.graph_diameter(g_grid, directed=False, method="exact", workers=2)
    d_ifub = bpath_scipy.graph_diameter(g_grid, directed=False, method="ifub", workers=2)
    assert math.isclose(d_ifub, d_exact, rel_tol=1e-12, abs_tol=1e-12)

    # 2. Asymmetric strongly connected directed random graphs
    for trial in range(6):
        n = 75
        # Backbone directed Hamiltonian cycle guarantees strong connectivity + random chords
        cyc_u = np.arange(n, dtype=np.int32)
        cyc_v = (cyc_u + 1) % n
        ch_u = rng.integers(0, n, size=3 * n, dtype=np.int32)
        ch_v = rng.integers(0, n, size=3 * n, dtype=np.int32)
        u = np.concatenate([cyc_u, ch_u])
        v = np.concatenate([cyc_v, ch_v])
        w = rng.uniform(0.1, 50.0, size=u.size)
        g_dir = sp.csr_matrix((w, (u, v)), shape=(n, n))
        g_dir.sum_duplicates()

        ref_diam = float(np.max(csg.dijkstra(g_dir, directed=True)))
        got_diam = bpath_scipy.graph_diameter(g_dir, directed=True, method="ifub", workers=2)
        assert math.isclose(got_diam, ref_diam, rel_tol=1e-12, abs_tol=1e-12), f"trial {trial}"

    # 3. Multi-component disconnected undirected graph (ignore_disconnected=False & True)
    g_c1 = _make_grid_csr(7, 7, float_weights=True, seed=1)
    g_c2 = _make_grid_csr(8, 8, float_weights=True, seed=2)
    g_disc = sp.block_diag([g_c1, g_c2], format="csr")
    assert math.isinf(bpath_scipy.graph_diameter(g_disc, directed=False, method="ifub"))
    d_ign_ifub = bpath_scipy.graph_diameter(
        g_disc, directed=False, ignore_disconnected=True, method="ifub", workers=2
    )
    d_ign_exact = bpath_scipy.graph_diameter(
        g_disc, directed=False, ignore_disconnected=True, method="exact", workers=2
    )
    assert math.isclose(d_ign_ifub, d_ign_exact, rel_tol=1e-12, abs_tol=1e-12)


def test_harmonic_incoming_closeness_and_brandes_betweenness():
    # Directed graph where incoming != outgoing
    g_dir = sp.csr_matrix(
        ([1.0, 2.0, 4.0, 1.5], ([0, 1, 0, 2], [1, 2, 2, 0])),
        shape=(4, 4),
        dtype=np.float64,
    )
    d_mat = csg.dijkstra(g_dir, directed=True)

    # Incoming closeness on G equals outgoing closeness on G.T
    cc_in = bpath_scipy.closeness_centrality(g_dir, directed=True, incoming=True)
    cc_gt = bpath_scipy.closeness_centrality(g_dir.T.tocsr(), directed=True, incoming=False)
    np.testing.assert_allclose(cc_in, cc_gt, rtol=1e-12, atol=1e-12)

    # Harmonic centrality (outgoing & incoming, raw & normalized)
    hc_out = bpath_scipy.harmonic_centrality(g_dir, directed=True, normalized=False)
    hc_norm = bpath_scipy.harmonic_centrality(g_dir, directed=True, normalized=True)
    expected_hc = np.zeros(4)
    for i in range(4):
        for j in range(4):
            if i != j and np.isfinite(d_mat[i, j]) and d_mat[i, j] > 0:
                expected_hc[i] += 1.0 / d_mat[i, j]
    np.testing.assert_allclose(hc_out, expected_hc, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(hc_norm, expected_hc / 3.0, rtol=1e-12, atol=1e-12)

    # Brandes betweenness oracle parity (including equal-weight shortest-path ties!)
    g_ties = _make_grid_csr(6, 6, float_weights=False, seed=12)
    for directed in (True, False):
        for normalized in (True, False):
            for endpoints in (False, True):
                ref_bc = _reference_brandes(
                    g_ties, directed=directed, normalized=normalized, endpoints=endpoints
                )
                bc_1t = bpath_scipy.betweenness_centrality(
                    g_ties,
                    directed=directed,
                    normalized=normalized,
                    endpoints=endpoints,
                    workers=1,
                )
                bc_4t = bpath_scipy.betweenness_centrality(
                    g_ties,
                    directed=directed,
                    normalized=normalized,
                    endpoints=endpoints,
                    workers=4,
                )
                np.testing.assert_allclose(bc_1t, ref_bc, rtol=1e-11, atol=1e-11)
                # Deterministic fixed-tile reduction across thread counts
                np.testing.assert_allclose(bc_4t, bc_1t, rtol=1e-14, atol=1e-14)

    # Sampled k-pivot approximation
    bc_k = bpath_scipy.betweenness_centrality(g_ties, k=12, seed=42, workers=2)
    assert bc_k.shape == (36,) and np.all(bc_k >= 0.0)


def test_farthest_point_sampling_and_landmark_isomap():
    # Unroll a clean 2D curved Swiss-Roll sheet in R^3 (N = 600)
    rng = np.random.default_rng(42)
    t = np.linspace(1.5 * np.pi, 4.5 * np.pi, 600) + rng.normal(0.0, 0.02, size=600)
    h = rng.uniform(0.0, 10.0, size=600)
    x = np.column_stack([t * np.cos(t), h, t * np.sin(t)])

    liso = bpath_scipy.LandmarkIsomap(
        n_neighbors=12, n_components=2, n_landmarks=32, workers=2, random_state=42
    )
    emb = liso.fit_transform(x)
    assert emb.shape == (600, 2)
    assert liso.landmarks_ is not None and liso.landmarks_.size == 32

    # First principal geodesic coordinate on Swiss Roll has arclength monotonic with t!
    corr0 = abs(float(np.corrcoef(emb[:, 0], t)[0, 1]))
    corr1 = abs(float(np.corrcoef(emb[:, 1], t)[0, 1]))
    assert max(corr0, corr1) > 0.97

    # Out-of-sample Nyström transform agrees closely with in-sample points
    emb_sub = liso.transform(x[:25])
    np.testing.assert_allclose(emb_sub, emb[:25], rtol=0.08, atol=0.8)


def test_geodesic_power_diagram_and_semidiscrete_ot_vs_exact_lp():
    g = _make_grid_csr(6, 6, float_weights=True, seed=108)
    n = g.shape[0]
    sites = np.array([0, 7, 28, 35], dtype=np.int32)
    weights = np.array([2.5, -1.0, 0.5, 4.0], dtype=np.float64)

    pd = bpath_scipy.geodesic_power_diagram(g, sites, weights, directed=False)
    d_sites = csg.dijkstra(g, directed=False, indices=sites)  # (4, 36)
    expected_vals = np.min(d_sites - weights[:, None], axis=0)
    np.testing.assert_allclose(pd.values, expected_vals, rtol=1e-12, atol=1e-12)
    assert math.isclose(float(np.sum(pd.cell_masses)), 1.0, rel_tol=1e-12)

    # Exact Semi-Discrete Optimal Transport check against SciPy HiGHS Linear Programming!
    rng = np.random.default_rng(77)
    mu = rng.uniform(0.5, 2.0, size=n)
    mu /= np.sum(mu)
    nu = np.array([0.20, 0.35, 0.15, 0.30], dtype=np.float64)

    # Ground-truth LP: min_{P >= 0} sum_{i,j} C[i,j] P[i,j] s.t. row_sums = mu, col_sums = nu
    c_mat = csg.dijkstra(g, directed=False)[:, sites]  # (N, K)
    k = sites.size
    a_eq = np.zeros((n + k, n * k), dtype=np.float64)
    for i in range(n):
        a_eq[i, i * k : (i + 1) * k] = 1.0
    for j in range(k):
        a_eq[n + j, j::k] = 1.0
    b_eq = np.concatenate([mu, nu])
    lp = linprog(c_mat.ravel(), A_eq=a_eq, b_eq=b_eq, bounds=(0, None), method="highs")
    assert lp.success

    ot_res = bpath_scipy.semidiscrete_ot_potentials(
        g, mu, sites, nu, directed=False, max_iter=200, tol=1e-6
    )
    # Weak duality always holds: dual_cost <= primal_opt; strong duality matches within ~1e-3!
    assert ot_res.transport_cost <= float(lp.fun) + 1e-9
    assert math.isclose(ot_res.transport_cost, float(lp.fun), rel_tol=1e-3, abs_tol=1e-3)


def test_v03_fallbacks_when_bpath_py_v02_installed(monkeypatch):
    """Verify bpath-scipy v0.3 works identically against older bpath-py v0.2 (GitHub CI)."""
    import bpath_py

    g = _make_grid_csr(6, 6, float_weights=False, seed=12)
    bg_c = bpath_scipy.BPathCSGraph.from_compact(g)

    bc_c99 = bpath_scipy.betweenness_centrality(g, workers=2)
    d_cmp_c99 = bpath_scipy.compact_dijkstra(bg_c, [0, 10, 35], workers=2)

    g_neg = sp.csr_matrix(([4.0, 2.0, -3.0], ([0, 0, 1], [1, 2, 2])), shape=(3, 3))
    j_c99 = bpath_scipy.johnson(g_neg)

    monkeypatch.delattr(bpath_py, "bellman_ford_potentials", raising=False)
    monkeypatch.delattr(bpath_py.CsrGraph, "brandes_betweenness", raising=False)
    monkeypatch.delattr(bpath_py.CompactGraph, "solve_batch", raising=False)

    bc_py = bpath_scipy.betweenness_centrality(g, workers=2)
    d_cmp_py = bpath_scipy.compact_dijkstra(bg_c, [0, 10, 35], workers=2)
    j_py = bpath_scipy.johnson(g_neg)

    np.testing.assert_allclose(bc_py, bc_c99, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(d_cmp_py, d_cmp_c99)
    np.testing.assert_allclose(j_py, j_c99, rtol=1e-12, atol=1e-12)
