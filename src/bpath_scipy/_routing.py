"""Goal-directed (A*, Bidirectional, ALT), road routing (FIFO, Turns), and Compact f32 solvers."""

from __future__ import annotations

import math

import bpath_py
import numpy as np
import scipy.sparse as sp
from bpath_py import PiecewiseLinearProfile, SolveInfo, SparseResult, TurnRule, TurnTable

from ._convert import BPathCSGraph, _compile_graph
from ._solver import (
    _get_compact_ws,
    _get_ws,
    _normalize_endpoint,
    _normalize_indices,
    _u32_to_scipy_i32_inplace,
)


def _ensure_bpath_graph(csgraph, *, directed: bool, unweighted: bool = False) -> BPathCSGraph:
    if (
        isinstance(csgraph, BPathCSGraph)
        and csgraph.directed == directed
        and csgraph.unweighted == unweighted
    ):
        return csgraph
    return BPathCSGraph(csgraph, directed=directed, unweighted=unweighted)


def astar_shortest_path(
    csgraph,
    start: int,
    goal: int,
    heuristic,
    *,
    directed: bool = True,
    unweighted: bool = False,
    workspace: bpath_py.Workspace | None = None,
    cache: bool = False,
) -> tuple[float, np.ndarray] | None:
    """Goal-directed ``A*`` shortest path using a 1D heuristic buffer or ``h(u)`` callable."""
    compiled = _compile_graph(csgraph, directed=directed, unweighted=unweighted, use_cache=cache)
    if compiled.has_negative:
        raise ValueError("astar_shortest_path requires non-negative edge weights")
    n = compiled.num_nodes
    assert compiled.graph is not None
    s = _normalize_endpoint(start, n)
    t = _normalize_endpoint(goal, n)
    h = heuristic if callable(heuristic) else np.ascontiguousarray(heuristic, dtype=np.float64)
    return compiled.graph.shortest_path_astar(s, t, h, workspace=_get_ws(workspace), as_numpy=True)


def bidirectional_shortest_path(
    csgraph,
    start: int,
    goal: int,
    *,
    directed: bool = True,
    unweighted: bool = False,
    workspace: bpath_py.Workspace | None = None,
) -> tuple[float, np.ndarray] | None:
    """Zero-preprocessing generational bidirectional shortest path."""
    bg = _ensure_bpath_graph(csgraph, directed=directed, unweighted=unweighted)
    s = _normalize_endpoint(start, bg.num_nodes)
    t = _normalize_endpoint(goal, bg.num_nodes)
    return bg.bidirectional.shortest_path_bidirectional(
        s, t, workspace=_get_ws(workspace), as_numpy=True
    )


def alt_landmarks(
    csgraph,
    k: int = 16,
    *,
    directed: bool = True,
    unweighted: bool = False,
    workspace: bpath_py.Workspace | None = None,
) -> tuple[BPathCSGraph, bpath_py.Landmarks]:
    """Precompute ``k`` peripheral ALT landmarks on a SciPy CSR graph."""
    bg = _ensure_bpath_graph(csgraph, directed=directed, unweighted=unweighted)
    return bg, bg.build_landmarks(k=int(k), workspace=_get_ws(workspace))


def alt_shortest_path(
    graph: BPathCSGraph,
    landmarks: bpath_py.Landmarks,
    start: int,
    goal: int,
    *,
    bidirectional: bool = False,
    workspace: bpath_py.Workspace | None = None,
) -> tuple[float, np.ndarray] | None:
    """Goal-directed ``ALT`` or symmetric ``Bi-ALT`` point-to-point shortest path."""
    if not isinstance(graph, BPathCSGraph):
        raise TypeError("graph must be a BPathCSGraph instance")
    s = _normalize_endpoint(start, graph.num_nodes)
    t = _normalize_endpoint(goal, graph.num_nodes)
    ws = _get_ws(workspace)
    if bidirectional:
        return graph.bidirectional.shortest_path_bidirectional_alt(
            landmarks, s, t, workspace=ws, as_numpy=True
        )
    return graph.raw.shortest_path_alt(landmarks, s, t, workspace=ws, as_numpy=True)


def time_dependent_dijkstra(
    csgraph,
    indices,
    departure_time: float,
    travel_time,
    *,
    directed: bool = True,
    return_predecessors: bool = False,
    workspace: bpath_py.Workspace | None = None,
    cache: bool = False,
):
    """Multi-source earliest-arrival solver over periodic FIFO travel-time profiles."""
    compiled = _compile_graph(csgraph, directed=directed, unweighted=False, use_cache=cache)
    if compiled.has_negative:
        raise ValueError("time_dependent_dijkstra requires non-negative base edge weights")
    n = compiled.num_nodes
    assert compiled.graph is not None
    flat_idx, _, _ = _normalize_indices(indices, n)
    if n == 0 or flat_idx.size == 0:
        dist = np.full(n, np.inf, dtype=np.float64)
        return (dist, np.full(n, np.int32(-9999))) if return_predecessors else dist

    unique_seeds = np.unique(flat_idx)
    dist = np.empty(n, dtype=np.float64)
    pr_u32 = np.empty(n, dtype=np.uint32) if return_predecessors else None
    compiled.graph.solve_time_dependent(
        unique_seeds,
        float(departure_time),
        travel_time,
        d_out=dist,
        pr_out=pr_u32,
        return_pred=return_predecessors,
        workspace=_get_ws(workspace),
        as_numpy=True,
    )
    if return_predecessors:
        assert pr_u32 is not None
        return dist, _u32_to_scipy_i32_inplace(pr_u32)
    return dist


def time_dependent_shortest_path(
    csgraph,
    start: int,
    goal: int,
    departure_time: float,
    travel_time,
    *,
    directed: bool = True,
    workspace: bpath_py.Workspace | None = None,
    cache: bool = False,
) -> tuple[float, np.ndarray] | None:
    """Point-to-point earliest-arrival route `(arrival_time, path)` under FIFO profiles."""
    compiled = _compile_graph(csgraph, directed=directed, unweighted=False, use_cache=cache)
    if compiled.has_negative:
        raise ValueError("time_dependent_shortest_path requires non-negative base weights")
    n = compiled.num_nodes
    assert compiled.graph is not None
    s = _normalize_endpoint(start, n)
    t = _normalize_endpoint(goal, n)
    return compiled.graph.shortest_path_time_dependent(
        s, t, float(departure_time), travel_time, workspace=_get_ws(workspace), as_numpy=True
    )


def _coerce_turn_table(turns, u_turn_penalty: float) -> TurnTable:
    if isinstance(turns, TurnTable):
        return turns
    rules: list[tuple[int, int, int, float]] = []
    for item in turns:
        if isinstance(item, TurnRule):
            rules.append((item.u, item.v, item.w, item.penalty))
        else:
            u, v, w, pen = item
            rules.append((int(u), int(v), int(w), float(pen)))
    return TurnTable(rules, u_turn_penalty=float(u_turn_penalty))


def turn_restricted_shortest_path(
    csgraph,
    turns,
    start: int,
    goal: int,
    *,
    u_turn_penalty: float = math.inf,
    directed: bool = True,
    workspace: bpath_py.Workspace | None = None,
    cache: bool = False,
) -> tuple[float, np.ndarray] | None:
    """Arc-state P2P shortest path with intersection turn rules/penalties (supports P-loops)."""
    compiled = _compile_graph(csgraph, directed=directed, unweighted=False, use_cache=cache)
    if compiled.has_negative:
        raise ValueError("turn_restricted_shortest_path requires non-negative edge weights")
    n = compiled.num_nodes
    assert compiled.graph is not None
    s = _normalize_endpoint(start, n)
    t = _normalize_endpoint(goal, n)
    tt = _coerce_turn_table(turns, u_turn_penalty)
    return compiled.graph.shortest_path_with_turns(
        tt, s, t, workspace=_get_ws(workspace), as_numpy=True
    )


def compact_dijkstra(
    csgraph,
    index: int,
    *,
    directed: bool = True,
    unweighted: bool = False,
    return_predecessors: bool = False,
    workspace: bpath_py.CompactWorkspace | None = None,
):
    """Half-RAM ``8 B/arc`` ``float32`` compact SSSP over a SciPy CSR graph."""
    bg = _ensure_bpath_graph(csgraph, directed=directed, unweighted=unweighted)
    s = _normalize_endpoint(index, bg.num_nodes)
    res = bg.compact.sssp(
        s,
        return_pred=return_predecessors,
        workspace=_get_compact_ws(workspace),
        as_numpy=True,
    )
    if return_predecessors:
        dist_f32, pr_u32, _ = res
        return dist_f32, _u32_to_scipy_i32_inplace(pr_u32)
    dist_f32, _ = res
    return dist_f32


def compact_sparse_dijkstra(
    csgraph,
    indices,
    limit: float,
    *,
    directed: bool = True,
    unweighted: bool = False,
    workspace: bpath_py.CompactWorkspace | None = None,
) -> sp.csr_array:
    """Half-RAM ``8 B/arc`` ``float32`` sublinear isochrone returning ``csr_array``."""
    limit_f = float(limit)
    if limit_f < 0.0:
        raise ValueError("limit must be >= 0")
    bg = _ensure_bpath_graph(csgraph, directed=directed, unweighted=unweighted)
    n = bg.num_nodes
    flat_idx, _, _ = _normalize_indices(indices, n)
    num_src = int(flat_idx.size)
    if num_src == 0:
        return sp.csr_array((0, n), dtype=np.float32)

    cws = _get_compact_ws(workspace)
    cg = bg.compact
    indptr = np.zeros(num_src + 1, dtype=np.int64)
    col_chunks: list[np.ndarray] = []
    val_chunks: list[np.ndarray] = []
    for i in range(num_src):
        hits = cg.driving_distance([int(flat_idx[i])], limit_f, workspace=cws, as_numpy=True)
        col_chunks.append(hits.nodes.astype(np.int32, copy=False))
        val_chunks.append(hits.distances)
        indptr[i + 1] = indptr[i] + int(hits.nodes.size)

    cols = np.concatenate(col_chunks)
    vals = np.concatenate(val_chunks)
    out = sp.csr_array((vals, cols, indptr), shape=(num_src, n), dtype=np.float32)
    out.sort_indices()
    return out


def compact_voronoi(
    csgraph,
    indices,
    *,
    limit: float = math.inf,
    directed: bool = True,
    unweighted: bool = False,
    return_predecessors: bool = False,
    workspace: bpath_py.CompactWorkspace | None = None,
):
    """Half-RAM ``8 B/arc`` ``float32`` multi-source Voronoi partition."""
    bg = _ensure_bpath_graph(csgraph, directed=directed, unweighted=unweighted)
    n = bg.num_nodes
    flat_idx, _, _ = _normalize_indices(indices, n)
    if n == 0 or flat_idx.size == 0:
        dist = np.full(n, np.inf, dtype=np.float32)
        if return_predecessors:
            empty = np.full(n, np.int32(-9999))
            return dist, empty.copy(), empty
        return dist

    hits = bg.compact.voronoi(
        np.unique(flat_idx),
        max_cost=float(limit),
        workspace=_get_compact_ws(workspace),
        as_numpy=True,
    )
    dist = np.full(n, np.inf, dtype=np.float32)
    if hits.nodes.size > 0:
        dist[hits.nodes] = hits.distances
    if not return_predecessors:
        return dist
    pred = np.full(n, np.int32(-9999))
    srcs = np.full(n, np.int32(-9999))
    if hits.nodes.size > 0:
        pred[hits.nodes] = _u32_to_scipy_i32_inplace(hits.predecessors)
        srcs[hits.nodes] = _u32_to_scipy_i32_inplace(hits.roots)
    return dist, pred, srcs


def compact_shortest_path_p2p(
    csgraph,
    start: int,
    goal: int,
    *,
    directed: bool = True,
    unweighted: bool = False,
    workspace: bpath_py.CompactWorkspace | None = None,
) -> tuple[float, np.ndarray] | None:
    """Half-RAM ``8 B/arc`` ``float32`` generational point-to-point shortest path."""
    bg = _ensure_bpath_graph(csgraph, directed=directed, unweighted=unweighted)
    s = _normalize_endpoint(start, bg.num_nodes)
    t = _normalize_endpoint(goal, bg.num_nodes)
    return bg.compact.shortest_path(s, t, workspace=_get_compact_ws(workspace), as_numpy=True)


__all__ = [
    "PiecewiseLinearProfile",
    "SolveInfo",
    "SparseResult",
    "TurnRule",
    "TurnTable",
    "alt_landmarks",
    "alt_shortest_path",
    "astar_shortest_path",
    "bidirectional_shortest_path",
    "compact_dijkstra",
    "compact_shortest_path_p2p",
    "compact_sparse_dijkstra",
    "compact_voronoi",
    "time_dependent_dijkstra",
    "time_dependent_shortest_path",
    "turn_restricted_shortest_path",
]
