"""SciPy csgraph validation, CSR ingestion, and weakref-backed graph cache."""

from __future__ import annotations

import math
import threading
import weakref
from collections import OrderedDict
from dataclasses import dataclass

import bpath_py
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import csgraph_from_dense, csgraph_from_masked

_MAX_CACHE_ENTRIES = 16
_CACHE_LOCK = threading.Lock()
_GRAPH_CACHE: OrderedDict[tuple, tuple[weakref.ref, _CompiledGraph]] = OrderedDict()


@dataclass
class _CompiledGraph:
    graph: bpath_py.CsrGraph | None
    num_nodes: int
    directed: bool
    unweighted: bool
    has_negative: bool = False


def clear_cache() -> None:
    """Clear the compiled-graph cache."""
    with _CACHE_LOCK:
        _GRAPH_CACHE.clear()


def _check_finite_and_negative(data: np.ndarray, *, unweighted: bool) -> tuple[bool, bool]:
    """Return ``(all_finite, has_negative)`` with zero temporary array allocation."""
    if data.size == 0:
        return True, False
    if np.issubdtype(data.dtype, np.integer) or data.dtype == np.bool_:
        if unweighted or np.issubdtype(data.dtype, np.unsignedinteger) or data.dtype == np.bool_:
            return True, False
        return True, bool(int(data.min()) < 0)

    dmin = float(data.min())
    dmax = float(data.max())
    # NumPy min/max propagate NaN and +/-inf directly without allocating a bool mask.
    all_finite = math.isfinite(dmin) and math.isfinite(dmax)
    if not all_finite:
        return False, False
    return True, (False if unweighted else dmin < 0.0)


def _normalize_to_csr(
    csgraph,
    *,
    directed: bool,
    unweighted: bool,
) -> tuple[sp.csr_matrix | sp.csr_array, bool]:
    if sp.issparse(csgraph):
        if csgraph.ndim != 2 or csgraph.shape[0] != csgraph.shape[1]:
            raise ValueError(
                f"compressed-sparse graph must be 2D square, got shape {csgraph.shape}"
            )
        csr = csgraph.tocsr(copy=False)
        if not csr.has_canonical_format:
            csr = csr.copy()
            csr.sum_duplicates()
        all_finite, has_neg = _check_finite_and_negative(csr.data, unweighted=unweighted)
        if not all_finite:
            n = int(csr.shape[0])
            coo = csr.tocoo(copy=False)
            data_f64 = np.asarray(coo.data, dtype=np.float64)
            keep = np.isfinite(data_f64)
            kept_data = data_f64[keep]
            csr = sp.csr_array((kept_data, (coo.row[keep], coo.col[keep])), shape=(n, n))
            has_neg = (
                False if unweighted else bool(kept_data.size > 0 and float(kept_data.min()) < 0.0)
            )
        return csr, has_neg

    if np.ma.isMaskedArray(csgraph):
        if csgraph.ndim != 2 or csgraph.shape[0] != csgraph.shape[1]:
            raise ValueError(
                f"compressed-sparse graph must be 2D square, got shape {csgraph.shape}"
            )
        csr = csgraph_from_masked(csgraph)
    else:
        arr = np.asarray(csgraph, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            raise ValueError(f"compressed-sparse graph must be 2D square, got shape {arr.shape}")
        csr = csgraph_from_dense(arr, null_value=0.0, nan_null=True, infinity_null=True)

    _, has_neg = _check_finite_and_negative(csr.data, unweighted=unweighted)
    return csr, has_neg


def _is_symmetric_csr(csr: sp.csr_matrix | sp.csr_array, *, unweighted: bool) -> bool:
    """Return True iff canonical ``csr`` equals its transpose (same pattern and weights)."""
    csc = csr.tocsc()
    if not (np.array_equal(csr.indptr, csc.indptr) and np.array_equal(csr.indices, csc.indices)):
        return False
    return unweighted or np.array_equal(csr.data, csc.data)


def _build_bpath_csr(
    csr: sp.csr_matrix | sp.csr_array,
    *,
    directed: bool,
    unweighted: bool,
) -> bpath_py.CsrGraph:
    n = int(csr.shape[0])
    nnz = int(csr.nnz)
    if n == 0 or nnz == 0:
        return bpath_py.CsrGraph.from_csr(
            n,
            np.zeros(n + 1, dtype=np.uint32),
            np.empty(0, dtype=np.uint32),
            np.empty(0, dtype=np.float64),
        )

    weights = (
        np.ones(nnz, dtype=np.float64)
        if unweighted
        else np.ascontiguousarray(csr.data, dtype=np.float64)
    )
    if directed or _is_symmetric_csr(csr, unweighted=unweighted):
        return bpath_py.CsrGraph.from_csr(
            n,
            np.ascontiguousarray(csr.indptr),
            np.ascontiguousarray(csr.indices),
            weights,
        )

    # Asymmetric undirected CSR: parallel forward/reverse arcs preserve min(G[i, j], G[j, i]).
    rows = np.repeat(np.arange(n, dtype=np.uint32), np.diff(csr.indptr))
    cols = np.ascontiguousarray(csr.indices, dtype=np.uint32)
    return bpath_py.CsrGraph.from_edges(n, rows, cols, weights, directed=False)


class BPathCSGraph:
    """Pre-compiled CSR graph wrapper for repeated queries, ALT landmarks, and compact f32."""

    def __init__(
        self,
        csgraph,
        *,
        directed: bool = True,
        unweighted: bool = False,
    ) -> None:
        csr, has_negative = _normalize_to_csr(csgraph, directed=directed, unweighted=unweighted)
        if has_negative:
            raise ValueError(
                "BPathCSGraph requires non-negative edge weights (use dijkstra() "
                "for automatic SciPy fallback on negative weights)"
            )
        self._csr_source = csr
        self._directed = bool(directed)
        self._unweighted = bool(unweighted)
        self._num_nodes = int(csr.shape[0])
        self._graph = _build_bpath_csr(csr, directed=directed, unweighted=unweighted)
        self._bi_graph: bpath_py.BiCsrGraph | None = None
        self._compact_graph: bpath_py.CompactGraph | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return (self._num_nodes, self._num_nodes)

    @property
    def num_nodes(self) -> int:
        return self._num_nodes

    @property
    def num_arcs(self) -> int:
        return self._graph.num_arcs

    @property
    def directed(self) -> bool:
        return self._directed

    @property
    def unweighted(self) -> bool:
        return self._unweighted

    @property
    def raw(self) -> bpath_py.CsrGraph:
        return self._graph

    @property
    def bidirectional(self) -> bpath_py.BiCsrGraph:
        if self._bi_graph is None:
            self._bi_graph = self._graph.to_bidirectional()
        return self._bi_graph

    @property
    def compact(self) -> bpath_py.CompactGraph:
        if self._compact_graph is None:
            self._compact_graph = self._graph.to_compact()
        return self._compact_graph

    def build_landmarks(
        self, k: int = 16, *, workspace: bpath_py.Workspace | None = None
    ) -> bpath_py.Landmarks:
        """Precompute ``k`` peripheral ALT landmarks."""
        return bpath_py.Landmarks.build(self.bidirectional, int(k), workspace=workspace)


def _compile_graph(
    csgraph,
    *,
    directed: bool,
    unweighted: bool,
    use_cache: bool,
) -> _CompiledGraph:
    if isinstance(csgraph, BPathCSGraph):
        if csgraph.directed == bool(directed) and csgraph.unweighted == bool(unweighted):
            return _CompiledGraph(
                graph=csgraph.raw,
                num_nodes=csgraph.num_nodes,
                directed=csgraph.directed,
                unweighted=csgraph.unweighted,
                has_negative=False,
            )
        csgraph = csgraph._csr_source

    cache_key: tuple | None = None
    if use_cache and sp.issparse(csgraph) and csgraph.format == "csr":
        if csgraph.has_canonical_format:
            cache_key = (
                id(csgraph),
                int(csgraph.shape[0]),
                int(csgraph.nnz),
                int(csgraph.indptr.ctypes.data),
                int(csgraph.indices.ctypes.data),
                int(csgraph.data.ctypes.data),
                bool(directed),
                bool(unweighted),
            )
            with _CACHE_LOCK:
                hit = _GRAPH_CACHE.get(cache_key)
                if hit is not None:
                    ref, compiled = hit
                    if ref() is csgraph:
                        _GRAPH_CACHE.move_to_end(cache_key)
                        return compiled
                    del _GRAPH_CACHE[cache_key]

    csr, has_negative = _normalize_to_csr(csgraph, directed=directed, unweighted=unweighted)
    if has_negative:
        return _CompiledGraph(
            graph=None,
            num_nodes=int(csr.shape[0]),
            directed=bool(directed),
            unweighted=bool(unweighted),
            has_negative=True,
        )

    compiled = _CompiledGraph(
        graph=_build_bpath_csr(csr, directed=directed, unweighted=unweighted),
        num_nodes=int(csr.shape[0]),
        directed=bool(directed),
        unweighted=bool(unweighted),
        has_negative=False,
    )

    if cache_key is not None:
        try:
            ref = weakref.ref(csgraph)
        except TypeError:
            ref = None
        if ref is not None:
            with _CACHE_LOCK:
                _GRAPH_CACHE[cache_key] = (ref, compiled)
                _GRAPH_CACHE.move_to_end(cache_key)
                while len(_GRAPH_CACHE) > _MAX_CACHE_ENTRIES:
                    _GRAPH_CACHE.popitem(last=False)

    return compiled
