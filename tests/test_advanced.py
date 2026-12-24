"""Oracle tests for Johnson (negative edges), k_nearest_csr, v0.2 routing, metrics, and sklearn."""

from __future__ import annotations

import math
import sys
import types

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.csgraph as csg

import bpath_scipy


def _make_grid_csr(rows: int, cols: int, seed: int = 23) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    n = rows * cols
    idx = np.arange(n, dtype=np.int32).reshape(rows, cols)
    u = np.concatenate(
        [idx[:, :-1].ravel(), idx[:, 1:].ravel(), idx[:-1, :].ravel(), idx[1:, :].ravel()]
    )
    v = np.concatenate(
        [idx[:, 1:].ravel(), idx[:, :-1].ravel(), idx[1:, :].ravel(), idx[:-1, :].ravel()]
    )
    w = rng.integers(1, 30, size=u.size).astype(np.float64)
    mat = sp.csr_matrix((w, (u, v)), shape=(n, n), dtype=np.float64)
    mat.sum_duplicates()
    return mat


def _assert_valid_johnson_predecessors(
    csr: sp.csr_matrix,
    dist: np.ndarray,
    pred: np.ndarray,
    src: int,
) -> None:
    n = csr.shape[0]
    coo = csr.tocoo()
    edge_w: dict[tuple[int, int], float] = {}
    for r, c, val in zip(coo.row, coo.col, coo.data, strict=True):
        key = (int(r), int(c))
        if key not in edge_w or float(val) < edge_w[key]:
            edge_w[key] = float(val)

    assert pred.dtype == np.int32
    for v in range(n):
        if v == src or not np.isfinite(dist[v]):
            assert pred[v] == -9999
        else:
            p = int(pred[v])
            assert (p, v) in edge_w
            assert np.isclose(dist[p] + edge_w[(p, v)], dist[v], rtol=1e-11, atol=1e-11)


def test_johnson_negative_weights_and_cycles():
    # Directed graph with negative edges and explicit 0.0 edge, no negative cycle:
    # 0 -> 1 (4.0), 0 -> 2 (2.0), 1 -> 2 (-3.0), 2 -> 3 (0.0), 3 -> 1 (4.0) [cycle 1->2->3->1 = +1]
    u = [0, 0, 1, 2, 3]
    v = [1, 2, 2, 3, 1]
    w = [4.0, 2.0, -3.0, 0.0, 4.0]
    g = sp.csr_matrix((w, (u, v)), shape=(5, 5), dtype=np.float64)

    for idx in [None, 0, [0, 1, 4], [[0, 1], [2, 3]], []]:
        ref_d, ref_p = csg.johnson(g, directed=True, indices=idx, return_predecessors=True)
        got_d, got_p = bpath_scipy.johnson(
            g, directed=True, indices=idx, return_predecessors=True, workers=2
        )
        assert got_d.shape == ref_d.shape
        assert got_p.shape == ref_p.shape and got_p.dtype == np.int32
        np.testing.assert_allclose(got_d, ref_d, rtol=1e-12, atol=1e-12)

    # unweighted=True ignores negative values and treats present arcs as weight 1
    np.testing.assert_allclose(
        bpath_scipy.johnson(g, unweighted=True),
        csg.johnson(g, unweighted=True),
    )

    # shortest_path(method='J') and method='auto' route negative weights through johnson
    np.testing.assert_allclose(
        bpath_scipy.shortest_path(g, method="J", workers=2),
        csg.shortest_path(g, method="J"),
    )
    np.testing.assert_allclose(
        bpath_scipy.shortest_path(g, method="auto", workers=2),
        csg.shortest_path(g, method="auto"),
    )

    # Negative 3-cycle: 1 -> 2 (-3), 2 -> 3 (0), 3 -> 1 (2) => sum = -1
    g_cyc = sp.csr_matrix(([4.0, -3.0, 0.0, 2.0], ([0, 1, 2, 3], [1, 2, 3, 1])), shape=(4, 4))
    with pytest.raises(bpath_scipy.NegativeCycleError):
        bpath_scipy.johnson(g_cyc, indices=0)

    # Negative self-loop on 1x1 graph
    g_self = sp.csr_matrix(([-0.5], ([0], [0])), shape=(1, 1))
    with pytest.raises(bpath_scipy.NegativeCycleError):
        bpath_scipy.johnson(g_self)

    # Undirected graph with a negative edge immediately forms a 2-hop negative cycle
    g_undir_neg = sp.csr_matrix(([-2.0], ([0], [1])), shape=(3, 3))
    with pytest.raises(csg.NegativeCycleError):
        csg.johnson(g_undir_neg, directed=False)
    with pytest.raises(bpath_scipy.NegativeCycleError):
        bpath_scipy.johnson(g_undir_neg, directed=False)


def test_johnson_potential_shifted_fuzz_oracle():
    rng = np.random.default_rng(202612)
    for trial in range(25):
        n = int(rng.integers(12, 65))
        m = int(rng.integers(n, 4 * n))
        u = rng.integers(0, n, size=m, dtype=np.int32)
        v = rng.integers(0, n, size=m, dtype=np.int32)
        keep = u != v
        u, v = u[keep], v[keep]
        # Guarantee zero negative cycles while making ~45% of edges strictly negative:
        # w(u, v) = pos(u, v) + pot[v] - pot[u], deduplicated per (u, v).
        pot = rng.uniform(-40.0, 40.0, size=n)
        best: dict[tuple[int, int], float] = {}
        for ui, vi, base_w in zip(
            u.tolist(), v.tolist(), rng.uniform(0.2, 20.0, size=u.size).tolist(), strict=True
        ):
            wt = base_w + pot[vi] - pot[ui]
            if (ui, vi) not in best or wt < best[(ui, vi)]:
                best[(ui, vi)] = wt
        rows = [k[0] for k in best]
        cols = [k[1] for k in best]
        vals = list(best.values())
        g = sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)

        idx = None if trial % 3 == 0 else rng.integers(0, n, size=4).tolist()
        ref_d, ref_p = csg.johnson(g, directed=True, indices=idx, return_predecessors=True)
        got_d, got_p = bpath_scipy.johnson(
            g, directed=True, indices=idx, return_predecessors=True, workers=2
        )
        np.testing.assert_allclose(got_d, ref_d, rtol=1e-11, atol=1e-11)
        if idx is None:
            _assert_valid_johnson_predecessors(g, got_d[0], got_p[0], 0)
        else:
            _assert_valid_johnson_predecessors(g, got_d[0], got_p[0], idx[0])


def test_k_nearest_csr_oracle():
    g = _make_grid_csr(18, 18, seed=77)
    n = g.shape[0]
    ref_all = csg.dijkstra(g)

    for include_self in (False, True):
        knn = bpath_scipy.k_nearest_csr(g, k=12, include_self=include_self, workers=4)
        assert sp.issparse(knn) and knn.shape == (n, n)
        for i in range(n):
            lo, hi = int(knn.indptr[i]), int(knn.indptr[i + 1])
            cols = knn.indices[lo:hi]
            vals = knn.data[lo:hi]
            assert cols.size == 12
            assert np.all(np.diff(cols) > 0)
            if include_self:
                assert i in cols.tolist()
            else:
                assert i not in cols.tolist()
            np.testing.assert_allclose(vals, ref_all[i, cols], rtol=1e-12, atol=1e-12)
            rank_idx = 11 if include_self else 12
            kth = np.partition(ref_all[i], rank_idx)[rank_idx]
            assert np.all(vals <= kth + 1e-12)

    # Subset indices + radius limit + k=0
    sub_knn = bpath_scipy.k_nearest_csr(g, k=10, indices=[0, 50, 100], limit=25.0, workers=2)
    assert sub_knn.shape == (3, n)
    assert np.all(sub_knn.data <= 25.0 + 1e-12)
    empty_knn = bpath_scipy.k_nearest_csr(g, k=0, indices=[0, 1])
    assert empty_knn.shape == (2, n) and empty_knn.nnz == 0


def test_v02_astar_bidirectional_fifo_turns_and_compact_suite():
    rows, cols = 20, 20
    n = rows * cols
    g = _make_grid_csr(rows, cols, seed=33)
    start, goal = 0, n - 1
    ref_cost = float(csg.dijkstra(g, indices=start)[goal])

    # Admissible heuristic: 1.0 * Manhattan distance (since min edge weight >= 1)
    gx, gy = goal % cols, goal // cols
    xs = np.arange(n, dtype=np.float64) % cols
    ys = np.arange(n, dtype=np.float64) // cols
    h_arr = np.abs(xs - gx) + np.abs(ys - gy)

    res_astar_arr = bpath_scipy.astar_shortest_path(g, start, goal, h_arr)
    res_astar_fn = bpath_scipy.astar_shortest_path(
        g, start, goal, lambda u: float(abs(u % cols - gx) + abs(u // cols - gy))
    )
    res_bi = bpath_scipy.bidirectional_shortest_path(g, start, goal)
    for res in (res_astar_arr, res_astar_fn, res_bi):
        assert res is not None
        cost, path = res
        assert math.isclose(cost, ref_cost, rel_tol=1e-12, abs_tol=1e-12)
        assert int(path[0]) == start and int(path[-1]) == goal

    # Periodic FIFO time-dependent routing
    rush = bpath_scipy.PiecewiseLinearProfile([(0.0, 2.0), (8.0, 6.0), (20.0, 2.0)], period=24.0)
    g_td = sp.csr_matrix(
        ([2.0, 2.0, 1.0, 1.0, 1.0], ([0, 1, 1, 2, 3], [1, 4, 2, 3, 1])),
        shape=(5, 5),
        dtype=np.float64,
    )
    td_p2p = bpath_scipy.time_dependent_shortest_path(g_td, 0, 4, 8.0, rush)
    assert td_p2p is not None
    expected_arr = 8.0 + rush.eval(8.0) + rush.eval(8.0 + rush.eval(8.0))
    assert math.isclose(td_p2p[0], expected_arr, abs_tol=1e-12)
    assert td_p2p[1].tolist() == [0, 1, 4]

    td_d, td_p = bpath_scipy.time_dependent_dijkstra(g_td, [0], 8.0, rush, return_predecessors=True)
    assert math.isclose(td_d[4], expected_arr, abs_tol=1e-12)
    assert td_p.dtype == np.int32 and td_p[0] == -9999 and td_p[4] == 1

    # Turn restrictions with mandatory P-loop (0->1->4 forbidden => 0->1->2->3->1->4 = 7.0)
    tr_tuple = bpath_scipy.turn_restricted_shortest_path(
        g_td, [(0, 1, 4, math.inf)], 0, 4, u_turn_penalty=math.inf
    )
    assert tr_tuple is not None
    assert math.isclose(tr_tuple[0], 7.0, abs_tol=1e-12)
    assert tr_tuple[1].tolist() == [0, 1, 2, 3, 1, 4]

    tt = bpath_scipy.TurnTable([bpath_scipy.TurnRule.forbidden(0, 1, 4)], u_turn_penalty=math.inf)
    tr_table = bpath_scipy.turn_restricted_shortest_path(g_td, tt, 0, 4)
    assert tr_table is not None and tr_table[1].tolist() == [0, 1, 2, 3, 1, 4]

    # Half-RAM compact f32 suite: sparse isochrone, Voronoi, and P2P
    c_iso = bpath_scipy.compact_sparse_dijkstra(g, [0, 200], limit=60.0)
    ref_iso = csg.dijkstra(g, indices=[0, 200], limit=60.0)
    assert c_iso.dtype == np.float32 and c_iso.shape == (2, n)
    for row_i in range(2):
        dense_row = np.full(n, np.inf, dtype=np.float32)
        lo, hi = int(c_iso.indptr[row_i]), int(c_iso.indptr[row_i + 1])
        dense_row[c_iso.indices[lo:hi]] = c_iso.data[lo:hi]
        finite = np.isfinite(ref_iso[row_i])
        np.testing.assert_allclose(dense_row[finite], ref_iso[row_i, finite], rtol=1e-5, atol=1e-5)

    c_vd, c_vp, c_vs = bpath_scipy.compact_voronoi(g, [0, n - 1], return_predecessors=True)
    ref_vd, _, _ = csg.dijkstra(g, indices=[0, n - 1], return_predecessors=True, min_only=True)
    assert c_vd.dtype == np.float32 and c_vp.dtype == np.int32 and c_vs.dtype == np.int32
    np.testing.assert_allclose(c_vd, ref_vd, rtol=1e-5, atol=1e-5)

    c_p2p = bpath_scipy.compact_shortest_path_p2p(g, start, goal)
    assert c_p2p is not None and math.isclose(c_p2p[0], ref_cost, rel_tol=1e-5, abs_tol=1e-5)


def test_streaming_dijkstra_chunks_and_whole_graph_metrics():
    g = _make_grid_csr(10, 10, seed=51)
    n = g.shape[0]
    ref_d, ref_p = csg.dijkstra(g, return_predecessors=True)

    # Stream in chunks of 17 rows with return_predecessors=True and workers=3
    got_d_parts = []
    got_p_parts = []
    got_idx_parts = []
    for sub_idx, d_chunk, p_chunk in bpath_scipy.dijkstra_chunks(
        g, chunk_size=17, return_predecessors=True, workers=3, copy_chunks=True
    ):
        got_idx_parts.append(sub_idx)
        got_d_parts.append(d_chunk)
        got_p_parts.append(p_chunk)
    np.testing.assert_array_equal(np.concatenate(got_idx_parts), np.arange(n, dtype=np.uint32))
    np.testing.assert_allclose(np.vstack(got_d_parts), ref_d)
    assert np.vstack(got_p_parts).dtype == np.int32

    # Zero-copy reusable buffer mode (copy_chunks=False)
    row_sums = []
    for _, d_view in bpath_scipy.dijkstra_chunks(g, chunk_size=23, workers=2, copy_chunks=False):
        row_sums.append(np.sum(d_view, axis=1))
    np.testing.assert_allclose(np.concatenate(row_sums), np.sum(ref_d, axis=1))

    # Eccentricity & diameter on connected graph
    ecc = bpath_scipy.eccentricity(g, chunk_size=19, workers=3)
    np.testing.assert_allclose(ecc, np.max(ref_d, axis=1))
    assert math.isclose(bpath_scipy.eccentricity(g, indices=0), float(np.max(ref_d[0])))
    diam = bpath_scipy.graph_diameter(g, chunk_size=19, workers=3)
    assert math.isclose(diam, float(np.max(ref_d)))

    # Closeness centrality (both raw and Wasserman-Faust improved)
    cc_raw = bpath_scipy.closeness_centrality(g, wf_improved=False, chunk_size=21, workers=3)
    cc_wf = bpath_scipy.closeness_centrality(g, wf_improved=True, chunk_size=21, workers=3)
    expected_cc = (n - 1) / np.sum(ref_d, axis=1)
    np.testing.assert_allclose(cc_raw, expected_cc, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cc_wf, expected_cc, rtol=1e-12, atol=1e-12)

    # Disconnected graph metrics (2 components of sizes 3 and 2)
    g_disc = sp.csr_matrix(
        ([2.0, 3.0, 5.0], ([0, 1, 3], [1, 2, 4])), shape=(5, 5), dtype=np.float64
    )
    assert math.isinf(bpath_scipy.graph_diameter(g_disc, directed=False))
    assert math.isclose(
        bpath_scipy.graph_diameter(g_disc, directed=False, ignore_disconnected=True), 5.0
    )
    ecc_fin = bpath_scipy.eccentricity(g_disc, directed=False, ignore_disconnected=True)
    np.testing.assert_allclose(ecc_fin, [5.0, 3.0, 5.0, 5.0, 5.0])

    cc_disc_wf = bpath_scipy.closeness_centrality(g_disc, directed=False, wf_improved=True)
    # Component {0,1,2}: from node 0, distances to {1,2} are 2 and 5 (sum=7, cnt=2, N-1=4):
    # wf closeness = (2 / 7) * (2 / 4) = 1 / 7
    assert math.isclose(cc_disc_wf[0], 1.0 / 7.0, rel_tol=1e-12)


def test_patch_scipy_johnson_and_sklearn_by_value_consumers(monkeypatch):
    orig_d = csg.dijkstra
    orig_sp = csg.shortest_path
    orig_j = csg.johnson

    fake_isomap = types.ModuleType("sklearn.manifold._isomap")
    fake_isomap.shortest_path = orig_sp
    fake_graph = types.ModuleType("sklearn.utils.graph")
    fake_graph.single_source_shortest_path_length = None
    fake_graph.dijkstra = orig_d
    fake_graph.shortest_path = orig_sp

    monkeypatch.setitem(sys.modules, "sklearn.manifold._isomap", fake_isomap)
    monkeypatch.setitem(sys.modules, "sklearn.utils.graph", fake_graph)

    g_neg = sp.csr_matrix(([4.0, 2.0, -3.0], ([0, 0, 1], [1, 2, 2])), shape=(3, 3))
    ref_neg = orig_j(g_neg)

    with bpath_scipy.use_bpath(workers=2, cache=True):
        assert csg.johnson is not orig_j
        assert fake_isomap.shortest_path is csg.shortest_path
        assert fake_graph.dijkstra is csg.dijkstra
        assert fake_graph.shortest_path is csg.shortest_path
        np.testing.assert_allclose(csg.johnson(g_neg), ref_neg)
        np.testing.assert_allclose(fake_isomap.shortest_path(g_neg, method="auto"), ref_neg)

    assert csg.johnson is orig_j
    assert fake_isomap.shortest_path is orig_sp
    assert fake_graph.dijkstra is orig_d
    assert fake_graph.shortest_path is orig_sp


def test_python_fallback_when_c99_batch_methods_absent(monkeypatch):
    g = _make_grid_csr(10, 10, seed=19)
    bg = bpath_scipy.BPathCSGraph(g)
    ref_d, ref_p = csg.dijkstra(g, indices=[0, 15, 99], return_predecessors=True)
    ref_knn = bpath_scipy.k_nearest_csr(bg, k=6, indices=[0, 15, 99], workers=2)

    monkeypatch.delattr(type(bg.raw), "solve_batch", raising=False)
    monkeypatch.delattr(type(bg.raw), "query_sparse_csr_buffers", raising=False)

    for workers in (1, 2):
        got_d, got_p = bpath_scipy.dijkstra(
            bg, indices=[0, 15, 99], return_predecessors=True, workers=workers
        )
        np.testing.assert_allclose(got_d, ref_d)
        assert got_p.dtype == np.int32

    got_knn = bpath_scipy.k_nearest_csr(bg, k=6, indices=[0, 15, 99], workers=2)
    np.testing.assert_array_equal(got_knn.indptr, ref_knn.indptr)
    np.testing.assert_array_equal(got_knn.indices, ref_knn.indices)
    np.testing.assert_allclose(got_knn.data, ref_knn.data)
