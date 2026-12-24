"""Exhaustive 1-to-1 oracle parity tests against scipy.sparse.csgraph."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.csgraph as csg

import bpath_scipy


def _make_random_csr(
    rng: np.random.Generator,
    n: int,
    m: int,
    *,
    integer_weights: bool = False,
    allow_zero: bool = False,
) -> sp.csr_matrix:
    u = rng.integers(0, n, size=m, dtype=np.int32)
    v = rng.integers(0, n, size=m, dtype=np.int32)
    if integer_weights:
        lo = 0 if allow_zero else 1
        w = rng.integers(lo, 100, size=m).astype(np.float64)
    else:
        w = rng.uniform(0.0 if allow_zero else 0.01, 100.0, size=m)
    mat = sp.csr_matrix((w, (u, v)), shape=(n, n))
    mat.sum_duplicates()
    return mat


def _assert_predecessors_valid(
    csr: sp.csr_matrix,
    dist: np.ndarray,
    pred: np.ndarray,
    seeds: list[int],
    *,
    directed: bool = True,
    unweighted: bool = False,
) -> None:
    """Verify predecessor tree reconstructs exact distances (ties may pick any valid parent)."""
    n = csr.shape[0]
    seed_set = set(seeds)
    # Build lookup map for edge weight (u -> v)
    edge_w: dict[tuple[int, int], float] = {}
    coo = csr.tocoo()
    for r, c, val in zip(coo.row, coo.col, coo.data, strict=True):
        if not np.isfinite(val):
            continue
        w = 1.0 if unweighted else float(val)
        key = (int(r), int(c))
        if key not in edge_w or w < edge_w[key]:
            edge_w[key] = w
        if not directed:
            rkey = (int(c), int(r))
            if rkey not in edge_w or w < edge_w[rkey]:
                edge_w[rkey] = w

    assert pred.dtype == np.int32
    for v in range(n):
        if v in seed_set or not np.isfinite(dist[v]):
            assert pred[v] == -9999
        else:
            p = int(pred[v])
            assert 0 <= p < n
            assert (p, v) in edge_w
            assert np.isclose(dist[p] + edge_w[(p, v)], dist[v], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("directed", [True, False])
@pytest.mark.parametrize("unweighted", [False, True])
@pytest.mark.parametrize("fmt", ["csr", "csr_array", "csc", "coo", "dense", "masked"])
def test_input_formats_match_scipy(directed, unweighted, fmt):
    rng = np.random.default_rng(42)
    base = _make_random_csr(rng, 40, 140, integer_weights=True)
    if fmt == "csr":
        g = base
    elif fmt == "csr_array":
        g = sp.csr_array(base)
    elif fmt == "csc":
        g = base.tocsc()
    elif fmt == "coo":
        g = base.tocoo()
    elif fmt == "dense":
        g = base.toarray()
    else:
        arr = base.toarray()
        g = np.ma.masked_where(arr == 0.0, arr)

    ref_d, ref_p = csg.dijkstra(
        g,
        directed=directed,
        indices=[0, 5, 19],
        return_predecessors=True,
        unweighted=unweighted,
    )
    got_d, got_p = bpath_scipy.dijkstra(
        g,
        directed=directed,
        indices=[0, 5, 19],
        return_predecessors=True,
        unweighted=unweighted,
    )
    assert got_d.shape == ref_d.shape and got_d.dtype == ref_d.dtype
    assert got_p.shape == ref_p.shape and got_p.dtype == np.int32
    np.testing.assert_allclose(got_d, ref_d, rtol=1e-12, atol=1e-12)
    for row_i, s in enumerate([0, 5, 19]):
        _assert_predecessors_valid(
            base, got_d[row_i], got_p[row_i], [s], directed=directed, unweighted=unweighted
        )


def test_explicit_zero_weights_and_duplicates_and_nonfinite():
    # Explicit 0.0 in CSR is a real zero-weight edge
    g_exp0 = sp.csr_matrix(([0.0, 2.5], ([0, 1], [1, 2])), shape=(4, 4))
    np.testing.assert_array_equal(
        bpath_scipy.dijkstra(g_exp0, indices=0), csg.dijkstra(g_exp0, indices=0)
    )
    np.testing.assert_array_equal(
        bpath_scipy.dijkstra(g_exp0, indices=0, unweighted=True),
        csg.dijkstra(g_exp0, indices=0, unweighted=True),
    )

    # Non-canonical CSR with duplicate entries (SciPy sums duplicates)
    g_dup = sp.csr_matrix(([10.0, 3.0, 4.0], ([0, 0, 1], [1, 1, 2])), shape=(3, 3))
    np.testing.assert_allclose(
        bpath_scipy.dijkstra(g_dup, indices=0), csg.dijkstra(g_dup, indices=0)
    )

    # Stored +inf / NaN entries treated as missing edges
    g_inf = sp.csr_matrix(([np.inf, np.nan, 2.0], ([0, 0, 1], [1, 2, 2])), shape=(3, 3))
    np.testing.assert_array_equal(
        bpath_scipy.dijkstra(g_inf, indices=0), csg.dijkstra(g_inf, indices=0)
    )

    # Boolean and integer CSR data dtypes + 2D indices with min_only=True
    g_bool = sp.csr_matrix(([True, False, True], ([0, 0, 1], [1, 2, 3])), shape=(4, 4))
    np.testing.assert_array_equal(
        bpath_scipy.dijkstra(g_bool, indices=0), csg.dijkstra(g_bool, indices=0)
    )
    np.testing.assert_array_equal(
        bpath_scipy.dijkstra(g_bool, indices=0, unweighted=True),
        csg.dijkstra(g_bool, indices=0, unweighted=True),
    )
    g_i32 = sp.csr_matrix((np.array([3, 4], dtype=np.int32), ([0, 1], [1, 2])), shape=(3, 3))
    np.testing.assert_array_equal(
        bpath_scipy.dijkstra(g_i32, indices=[[0, 1], [1, 2]], min_only=True),
        csg.dijkstra(g_i32, indices=[[0, 1], [1, 2]], min_only=True),
    )


def test_asymmetric_undirected_takes_minimum_arc():
    # 0->1 has weight 5.0, 1->0 has weight 2.0 => undirected shortest distance is 2.0
    g = sp.csr_matrix(([5.0, 2.0, 3.0], ([0, 1, 1], [1, 0, 2])), shape=(3, 3))
    ref = csg.dijkstra(g, directed=False, indices=0)
    got = bpath_scipy.dijkstra(g, directed=False, indices=0)
    np.testing.assert_allclose(got, ref)


def test_indices_shapes_negative_and_empty():
    rng = np.random.default_rng(7)
    g = _make_random_csr(rng, 25, 90)

    for idx in [0, -1, [0], [0, -1, 5], [[0, 1], [2, 3]], [], None]:
        ref = csg.dijkstra(g, indices=idx)
        got = bpath_scipy.dijkstra(g, indices=idx)
        assert got.shape == ref.shape
        np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)

    # 0x0 empty graph
    g0 = sp.csr_matrix((0, 0), dtype=np.float64)
    assert bpath_scipy.dijkstra(g0).shape == (0, 0)
    d0, p0 = bpath_scipy.dijkstra(g0, return_predecessors=True)
    assert d0.shape == (0, 0) and p0.shape == (0, 0) and p0.dtype == np.int32


@pytest.mark.parametrize("limit", [0.0, 15.0, 50.0, 200.0, np.inf])
@pytest.mark.parametrize("min_only", [False, True])
def test_limit_and_min_only_parity(limit, min_only):
    rng = np.random.default_rng(123)
    g = _make_random_csr(rng, 80, 320, integer_weights=True)
    seeds = [0, 7, 23, 7]  # deliberate duplicate to verify min_only dedup parity

    ref = csg.dijkstra(g, indices=seeds, return_predecessors=True, limit=limit, min_only=min_only)
    got = bpath_scipy.dijkstra(
        g, indices=seeds, return_predecessors=True, limit=limit, min_only=min_only
    )

    if min_only:
        ref_d, ref_p, ref_s = ref
        got_d, got_p, got_s = got
        assert got_d.shape == ref_d.shape
        assert got_p.shape == ref_p.shape and got_p.dtype == np.int32
        assert got_s.shape == ref_s.shape and got_s.dtype == np.int32
        np.testing.assert_allclose(got_d, ref_d, rtol=1e-12, atol=1e-12)
        # Unreachable nodes must have -9999 in both predecessors and sources
        unreach = ~np.isfinite(got_d)
        assert np.all(got_p[unreach] == -9999)
        assert np.all(got_s[unreach] == -9999)
        _assert_predecessors_valid(g, got_d, got_p, list(set(seeds)))
    else:
        ref_d, ref_p = ref
        got_d, got_p = got
        assert got_d.shape == ref_d.shape
        assert got_p.shape == ref_p.shape and got_p.dtype == np.int32
        np.testing.assert_allclose(got_d, ref_d, rtol=1e-12, atol=1e-12)
        for i, s in enumerate(seeds):
            _assert_predecessors_valid(g, got_d[i], got_p[i], [s])


def test_min_only_edge_cases():
    g = sp.csr_matrix(([1.0, 2.0], ([0, 1], [1, 2])), shape=(4, 4))
    for idx in [None, 0, []]:
        ref_d, ref_p, ref_s = csg.dijkstra(g, indices=idx, return_predecessors=True, min_only=True)
        got_d, got_p, got_s = bpath_scipy.dijkstra(
            g, indices=idx, return_predecessors=True, min_only=True
        )
        np.testing.assert_allclose(got_d, ref_d)
        np.testing.assert_array_equal(got_p, ref_p)
        np.testing.assert_array_equal(got_s, ref_s)

    with pytest.raises(ValueError, match="limit must be >= 0"):
        bpath_scipy.dijkstra(g, indices=0, limit=-0.5)

    np.testing.assert_array_equal(
        bpath_scipy.dijkstra(g, indices=0, limit=np.nan),
        csg.dijkstra(g, indices=0, limit=np.nan),
    )


def test_negative_weight_automatic_scipy_fallback():
    g_neg = sp.csr_matrix(([-1.0, 3.0], ([0, 1], [1, 2])), shape=(3, 3))
    with warnings.catch_warnings(record=True) as w_ref:
        warnings.simplefilter("always")
        ref = csg.dijkstra(g_neg, indices=0)
    with warnings.catch_warnings(record=True) as w_got:
        warnings.simplefilter("always")
        got = bpath_scipy.dijkstra(g_neg, indices=0)
    np.testing.assert_allclose(got, ref)
    assert len(w_got) == len(w_ref)

    # shortest_path auto fallback on negative weights
    ref_sp = csg.shortest_path(g_neg, method="auto", indices=0)
    got_sp = bpath_scipy.shortest_path(g_neg, method="auto", indices=0)
    np.testing.assert_allclose(got_sp, ref_sp)


@pytest.mark.parametrize("workers", [1, 2, 4, -1])
def test_multithreaded_batch_and_all_pairs(workers):
    rng = np.random.default_rng(99)
    g = _make_random_csr(rng, 120, 600, integer_weights=False)
    ref_d, ref_p = csg.dijkstra(g, indices=None, return_predecessors=True)
    got_d, got_p = bpath_scipy.dijkstra(g, indices=None, return_predecessors=True, workers=workers)
    np.testing.assert_allclose(got_d, ref_d, rtol=1e-12, atol=1e-12)
    assert got_p.dtype == np.int32
    for s in range(0, 120, 17):
        _assert_predecessors_valid(g, got_d[s], got_p[s], [s])


@pytest.mark.parametrize("method", ["auto", "D", "BF", "J", "FW"])
def test_shortest_path_methods_parity(method):
    rng = np.random.default_rng(2026)
    g = _make_random_csr(rng, 30, 120, integer_weights=True)
    idx = None if method == "FW" else [0, 7, 15]
    ref_d, ref_p = csg.shortest_path(
        g, method=method, directed=True, return_predecessors=True, indices=idx
    )
    got_d, got_p = bpath_scipy.shortest_path(
        g, method=method, directed=True, return_predecessors=True, indices=idx
    )
    np.testing.assert_allclose(got_d, ref_d, rtol=1e-12, atol=1e-12)
    assert got_p.shape == ref_p.shape and got_p.dtype == np.int32


def test_random_fuzz_oracle_across_weight_regimes():
    rng = np.random.default_rng(31415)
    for trial in range(25):
        n = int(rng.integers(10, 90))
        m = int(rng.integers(n, 5 * n))
        if trial % 3 == 0:
            g = _make_random_csr(rng, n, m, integer_weights=True, allow_zero=True)
        elif trial % 3 == 1:
            g = _make_random_csr(rng, n, m, integer_weights=False, allow_zero=False)
        else:
            # Extreme exponential weights spanning 15 orders of magnitude
            u = rng.integers(0, n, size=m, dtype=np.int32)
            v = rng.integers(0, n, size=m, dtype=np.int32)
            w = 10.0 ** rng.uniform(-6.0, 9.0, size=m)
            g = sp.csr_matrix((w, (u, v)), shape=(n, n))
            g.sum_duplicates()

        directed = bool(trial % 2 == 0)
        seeds = rng.integers(0, n, size=min(5, n)).tolist()
        ref = csg.dijkstra(g, directed=directed, indices=seeds)
        got = bpath_scipy.dijkstra(g, directed=directed, indices=seeds, cache=(trial % 2 == 1))
        np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-12)
    bpath_scipy.clear_cache()
