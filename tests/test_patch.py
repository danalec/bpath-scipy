"""Tests for patch_scipy / unpatch_scipy / use_bpath monkey-patching lifecycle."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.csgraph as csg

import bpath_scipy


def test_use_bpath_context_and_nesting():
    assert not bpath_scipy.is_patched()
    orig_d = csg.dijkstra
    orig_sp = csg.shortest_path

    g = sp.csr_matrix(([1.0, 4.0, 2.0], ([0, 0, 1], [1, 2, 2])), shape=(3, 3))
    expected = orig_d(g, indices=0)

    with bpath_scipy.use_bpath(workers=2, cache=True):
        assert bpath_scipy.is_patched()
        assert csg.dijkstra is not orig_d
        np.testing.assert_allclose(csg.dijkstra(g, indices=0), expected)
        np.testing.assert_allclose(csg.shortest_path(g, indices=0), expected)

        with bpath_scipy.use_bpath(workers=1, cache=False):
            assert bpath_scipy.is_patched()
            assert bpath_scipy._patch._PATCH_STACK[-1] == (1, False)
            np.testing.assert_allclose(csg.dijkstra(g, indices=0), expected)

        assert bpath_scipy.is_patched()
        assert bpath_scipy._patch._PATCH_STACK[-1] == (2, True)

    assert not bpath_scipy.is_patched()
    assert csg.dijkstra is orig_d
    assert csg.shortest_path is orig_sp


def test_use_bpath_restores_on_exception():
    orig_d = csg.dijkstra
    with pytest.raises(RuntimeError, match="boom"):
        with bpath_scipy.use_bpath():
            assert bpath_scipy.is_patched()
            raise RuntimeError("boom")
    assert not bpath_scipy.is_patched()
    assert csg.dijkstra is orig_d


def test_force_unpatch():
    orig_d = csg.dijkstra
    bpath_scipy.patch_scipy()
    bpath_scipy.patch_scipy()
    assert bpath_scipy.is_patched()
    bpath_scipy.unpatch_scipy(force=True)
    assert not bpath_scipy.is_patched()
    assert csg.dijkstra is orig_d
