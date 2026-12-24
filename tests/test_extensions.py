"""Tests for bpath-native SciPy extensions: BPathCSGraph, sparse_dijkstra, potentials, and ALT."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.csgraph as csg

import bpath_scipy


def _make_grid_csr(rows: int, cols: int, seed: int = 11) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    us: list[int] = []
    vs: list[int] = []
    ws: list[float] = []
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            if c + 1 < cols:
                v = u + 1
                w = float(rng.integers(1, 50))
                us.extend([u, v])
                vs.extend([v, u])
                ws.extend([w, w])
            if r + 1 < rows:
                v = u + cols
                w = float(rng.integers(1, 50))
                us.extend([u, v])
                vs.extend([v, u])
                ws.extend([w, w])
    n = rows * cols
    mat = sp.csr_matrix((ws, (us, vs)), shape=(n, n), dtype=np.float64)
    mat.sum_duplicates()
    return mat


def test_bpath_csgraph_wrapper_reuse():
    g = _make_grid_csr(20, 20)
    bg = bpath_scipy.BPathCSGraph(g, directed=True)
    assert bg.shape == (400, 400)
    assert bg.num_nodes == 400
    assert bg.num_arcs == g.nnz

    ws = bpath_scipy.Workspace()
    for src in [0, 42, 399]:
        ref = csg.dijkstra(g, indices=src)
        got = bpath_scipy.dijkstra(bg, indices=src, workspace=ws)
        np.testing.assert_allclose(got, ref)


def test_sparse_dijkstra_returns_exact_csr():
    g = _make_grid_csr(25, 25)
    seeds = [0, 312, 624]
    limit = 120.0

    ref = csg.dijkstra(g, indices=seeds, limit=limit)
    got_csr = bpath_scipy.sparse_dijkstra(g, seeds, limit=limit)
    assert sp.issparse(got_csr)
    assert got_csr.shape == (len(seeds), g.shape[0])

    for i in range(len(seeds)):
        row_dense = np.full(g.shape[0], np.inf, dtype=np.float64)
        lo, hi = got_csr.indptr[i], got_csr.indptr[i + 1]
        row_dense[got_csr.indices[lo:hi]] = got_csr.data[lo:hi]
        np.testing.assert_allclose(row_dense, ref[i])

    got_mt = bpath_scipy.sparse_dijkstra(g, seeds, limit=limit, workers=2)
    np.testing.assert_array_equal(got_mt.indptr, got_csr.indptr)
    np.testing.assert_array_equal(got_mt.indices, got_csr.indices)
    np.testing.assert_allclose(got_mt.data, got_csr.data)

    # Cardinality-capped k-NN mode
    knn = bpath_scipy.sparse_dijkstra(g, [312], max_settled=25)
    assert knn.nnz == 25
    ref_312 = csg.dijkstra(g, indices=312)
    cols = knn.indices
    np.testing.assert_allclose(knn.data, ref_312[cols])
    # All 25 settled vertices must be <= the 25th smallest true distance
    kth = np.partition(ref_312, 24)[24]
    assert np.all(knn.data <= kth + 1e-12)


def test_signed_seed_potentials():
    g = _make_grid_csr(15, 15)
    seeds = [0, 112, 224]
    pots = [-25.0, 10.5, 0.0]

    got_d, got_p, got_s = bpath_scipy.dijkstra_with_potentials(
        g, seeds, pots, return_predecessors=True
    )
    # Oracle: min_i (pots[i] + dist(seeds[i], v))
    all_d = csg.dijkstra(g, indices=seeds)
    oracle = np.min(all_d + np.asarray(pots)[:, None], axis=0)
    np.testing.assert_allclose(got_d, oracle, rtol=1e-12, atol=1e-12)
    assert got_p.dtype == np.int32 and got_s.dtype == np.int32
    for s in seeds:
        assert got_s[s] in seeds

    with pytest.raises(ValueError, match="finite"):
        bpath_scipy.dijkstra_with_potentials(g, [0], [np.nan])


def test_alt_and_bidirectional_alt_landmarks():
    g = _make_grid_csr(25, 25)
    bg, lm = bpath_scipy.alt_landmarks(g, k=8)
    assert lm.num_landmarks == 8

    for start, goal in [(0, 624), (10, 500), (312, 312)]:
        ref_d = csg.dijkstra(g, indices=start)[goal]
        d_alt, path_alt = bpath_scipy.alt_shortest_path(bg, lm, start, goal, bidirectional=False)
        d_bialt, path_bialt = bpath_scipy.alt_shortest_path(bg, lm, start, goal, bidirectional=True)
        assert np.isclose(d_alt, ref_d)
        assert np.isclose(d_bialt, ref_d)
        assert int(path_alt[0]) == start and int(path_alt[-1]) == goal
        assert int(path_bialt[0]) == start and int(path_bialt[-1]) == goal


def test_compact_dijkstra_f32():
    g = _make_grid_csr(20, 20)
    ref_d = csg.dijkstra(g, indices=0)
    got_d, got_p = bpath_scipy.compact_dijkstra(g, 0, return_predecessors=True)
    assert got_d.dtype == np.float32
    assert got_p.dtype == np.int32
    np.testing.assert_allclose(got_d, ref_d, rtol=1e-5, atol=1e-5)
    assert got_p[0] == -9999


def test_detected_kernel_string():
    k = bpath_scipy.detected_kernel()
    assert isinstance(k, str) and len(k) > 0
    assert bpath_scipy.kernel_is_supported(k)


def test_symmetric_undirected_avoids_arc_doubling():
    g = _make_grid_csr(20, 20)
    bg_undir = bpath_scipy.BPathCSGraph(g, directed=False)
    assert bg_undir.num_arcs == g.nnz
    np.testing.assert_allclose(
        bpath_scipy.dijkstra(bg_undir, directed=False, indices=0),
        csg.dijkstra(g, directed=False, indices=0),
    )


def test_shortest_path_p2p_and_reconstruct_path():
    g = _make_grid_csr(15, 15)
    d_full, pr_full = bpath_scipy.dijkstra(g, indices=0, return_predecessors=True)
    res = bpath_scipy.shortest_path_p2p(g, 0, 224)
    assert res is not None
    dist, path = res
    assert np.isclose(dist, d_full[224])
    assert int(path[0]) == 0 and int(path[-1]) == 224

    rec = bpath_scipy.reconstruct_path(pr_full, 0, 224)
    assert rec is not None
    assert int(rec[0]) == 0 and int(rec[-1]) == 224

    # 2D predecessor matrix and unreachable node
    g_disc = sp.csr_matrix(([2.0], ([0], [1])), shape=(3, 3))
    _, pr_2d = bpath_scipy.dijkstra(g_disc, return_predecessors=True)
    np.testing.assert_array_equal(bpath_scipy.reconstruct_path(pr_2d, 0, 1), [0, 1])
    assert bpath_scipy.reconstruct_path(pr_2d, 0, 2) is None
    assert bpath_scipy.shortest_path_p2p(g_disc, 0, 2) is None
    np.testing.assert_array_equal(bpath_scipy.reconstruct_path(pr_2d, 1, 1), [1])

    bpath_scipy.clear_workspace()
