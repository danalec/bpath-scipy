"""Goal-directed (A*, Bidirectional, ALT), road routing (FIFO, Turns), and Compact f32 solvers."""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor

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


def _ensure_compact_graph(csgraph, *, directed: bool, unweighted: bool = False) -> BPathCSGraph:
    """Ensure ``BPathCSGraph`` without materializing an unnecessary ``float64`` CSR."""
    if (
        isinstance(csgraph, BPathCSGraph)
        and csgraph.directed == directed
        and csgraph.unweighted == unweighted
    ):
        return csgraph
    return BPathCSGraph.from_compact(csgraph, directed=directed, unweighted=unweighted)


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
    min_only: bool = True,
    workers: int = 1,
    workspace: bpath_py.Workspace | None = None,
    cache: bool = False,
):
    """Multi-source earliest-arrival solver over periodic FIFO travel-time profiles.

    Defaults to ``min_only=True`` (minimum earliest arrival across ``indices``); pass
    ``min_only=False`` to compute one row per source across ``workers`` threads.
    """
    compiled = _compile_graph(csgraph, directed=directed, unweighted=False, use_cache=cache)
    if compiled.has_negative:
        raise ValueError("time_dependent_dijkstra requires non-negative base edge weights")
    n = compiled.num_nodes
    assert compiled.graph is not None
    flat_idx, orig_shape, is_scalar = _normalize_indices(indices, n)

    if min_only:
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

    num_src = int(flat_idx.size)
    if num_src == 0:
        out_shape = (*orig_shape, n)
        dist = np.empty(out_shape, dtype=np.float64)
        return (dist, np.empty(out_shape, dtype=np.int32)) if return_predecessors else dist

    dist_2d = np.empty((num_src, n), dtype=np.float64)
    pred_2d_u32 = np.empty((num_src, n), dtype=np.uint32) if return_predecessors else None
    n_workers = (os.cpu_count() or 1) if workers < 0 else max(1, int(workers))
    actual_w = min(n_workers, num_src)
    dep_f = float(departure_time)

    def _td_chunk(rows: np.ndarray) -> None:
        local_ws = _get_ws(workspace if actual_w == 1 else None)
        for r in rows:
            ri = int(r)
            pr_row = pred_2d_u32[ri] if pred_2d_u32 is not None else None
            compiled.graph.solve_time_dependent(
                [int(flat_idx[ri])],
                dep_f,
                travel_time,
                d_out=dist_2d[ri],
                pr_out=pr_row,
                return_pred=return_predecessors,
                workspace=local_ws,
                as_numpy=True,
            )
            if pr_row is not None:
                _u32_to_scipy_i32_inplace(pr_row)

    if actual_w <= 1:
        _td_chunk(np.arange(num_src))
    else:
        with ThreadPoolExecutor(max_workers=actual_w) as pool:
            for fut in [
                pool.submit(_td_chunk, ch)
                for ch in np.array_split(np.arange(num_src), actual_w)
                if ch.size > 0
            ]:
                fut.result()

    if is_scalar:
        if return_predecessors:
            assert pred_2d_u32 is not None
            return dist_2d[0], pred_2d_u32[0].view(np.int32)
        return dist_2d[0]

    out_shape = (*orig_shape, n)
    if return_predecessors:
        assert pred_2d_u32 is not None
        return dist_2d.reshape(out_shape), pred_2d_u32.view(np.int32).reshape(out_shape)
    return dist_2d.reshape(out_shape)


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
    indices=None,
    *,
    index: int | None = None,
    directed: bool = True,
    unweighted: bool = False,
    return_predecessors: bool = False,
    min_only: bool = False,
    workers: int = 1,
    workspace: bpath_py.CompactWorkspace | None = None,
):
    """Half-RAM ``8 B/arc`` ``float32`` compact SSSP / multi-source batch solver.

    Builds the ``8 B/arc`` ``CompactGraph`` directly in ``float32`` (zero ``float64``
    intermediate CSR) and supports scalar, 1D/2D ``indices``, ``None`` (all-pairs),
    ``min_only=True``, and multi-threaded execution via ``workers``.
    """
    if index is not None:
        if indices is not None:
            raise ValueError("Specify either 'indices' or legacy 'index', not both")
        indices = index

    bg = _ensure_compact_graph(csgraph, directed=directed, unweighted=unweighted)
    cg = bg.compact
    n = bg.num_nodes
    flat_idx, orig_shape, is_scalar = _normalize_indices(indices, n)

    if min_only:
        return compact_voronoi(
            bg,
            flat_idx,
            directed=directed,
            unweighted=unweighted,
            return_predecessors=return_predecessors,
            workspace=workspace,
        )

    num_src = int(flat_idx.size)
    if num_src == 0:
        out_shape = (*orig_shape, n)
        dist = np.empty(out_shape, dtype=np.float32)
        return (dist, np.empty(out_shape, dtype=np.int32)) if return_predecessors else dist

    if is_scalar:
        res = cg.sssp(
            int(flat_idx[0]),
            return_pred=return_predecessors,
            workspace=_get_compact_ws(workspace),
            as_numpy=True,
        )
        if return_predecessors:
            dist_f32, pr_u32, _ = res
            return dist_f32, _u32_to_scipy_i32_inplace(pr_u32)
        dist_f32, _ = res
        return dist_f32

    n_workers = (os.cpu_count() or 1) if workers < 0 else max(1, int(workers))
    dist_2d = np.empty((num_src, n), dtype=np.float32)
    pred_2d_u32 = np.empty((num_src, n), dtype=np.uint32) if return_predecessors else None

    if hasattr(cg, "solve_batch"):
        cg.solve_batch(
            flat_idx,
            workers=n_workers,
            no_pred_sentinel=-9999,
            d_out=dist_2d,
            pr_out=pred_2d_u32.view(np.int32) if pred_2d_u32 is not None else None,
            return_pred=return_predecessors,
        )
    elif n_workers == 1:
        cws = _get_compact_ws(workspace)
        for i in range(num_src):
            pr_row = pred_2d_u32[i] if pred_2d_u32 is not None else None
            cg.solve(
                [int(flat_idx[i])],
                d_out=dist_2d[i],
                pr_out=pr_row,
                return_pred=return_predecessors,
                workspace=cws,
                as_numpy=True,
            )
            if pr_row is not None:
                _u32_to_scipy_i32_inplace(pr_row)
    else:
        actual_w = min(n_workers, num_src)

        def _c_worker(rows: np.ndarray) -> None:
            local_cws = _get_compact_ws(None)
            for r in rows:
                ri = int(r)
                pr_row = pred_2d_u32[ri] if pred_2d_u32 is not None else None
                cg.solve(
                    [int(flat_idx[ri])],
                    d_out=dist_2d[ri],
                    pr_out=pr_row,
                    return_pred=return_predecessors,
                    workspace=local_cws,
                    as_numpy=True,
                )
                if pr_row is not None:
                    _u32_to_scipy_i32_inplace(pr_row)

        with ThreadPoolExecutor(max_workers=actual_w) as pool:
            for fut in [
                pool.submit(_c_worker, ch)
                for ch in np.array_split(np.arange(num_src), actual_w)
                if ch.size > 0
            ]:
                fut.result()

    out_shape = (*orig_shape, n)
    if return_predecessors:
        assert pred_2d_u32 is not None
        return dist_2d.reshape(out_shape), pred_2d_u32.view(np.int32).reshape(out_shape)
    return dist_2d.reshape(out_shape)


def compact_sparse_dijkstra(
    csgraph,
    indices,
    limit: float,
    *,
    directed: bool = True,
    unweighted: bool = False,
    workers: int = 1,
    workspace: bpath_py.CompactWorkspace | None = None,
) -> sp.csr_array:
    """Half-RAM ``8 B/arc`` ``float32`` sublinear isochrone returning ``csr_array``."""
    limit_f = float(limit)
    if limit_f < 0.0:
        raise ValueError("limit must be >= 0")
    bg = _ensure_compact_graph(csgraph, directed=directed, unweighted=unweighted)
    n = bg.num_nodes
    flat_idx, _, _ = _normalize_indices(indices, n)
    num_src = int(flat_idx.size)
    if num_src == 0:
        return sp.csr_array((0, n), dtype=np.float32)

    cg = bg.compact
    n_workers = (os.cpu_count() or 1) if workers < 0 else max(1, int(workers))
    actual_w = min(n_workers, num_src)
    row_cols: list[np.ndarray | None] = [None] * num_src
    row_vals: list[np.ndarray | None] = [None] * num_src
    counts = np.zeros(num_src, dtype=np.int64)

    def _run_rows(rows: np.ndarray) -> None:
        local_cws = _get_compact_ws(workspace if actual_w == 1 else None)
        for r in rows:
            ri = int(r)
            hits = cg.driving_distance(
                [int(flat_idx[ri])], limit_f, workspace=local_cws, as_numpy=True
            )
            row_cols[ri] = hits.nodes.astype(np.int32, copy=False)
            row_vals[ri] = hits.distances
            counts[ri] = int(hits.nodes.size)

    if actual_w <= 1:
        _run_rows(np.arange(num_src))
    else:
        with ThreadPoolExecutor(max_workers=actual_w) as pool:
            for fut in [
                pool.submit(_run_rows, ch)
                for ch in np.array_split(np.arange(num_src), actual_w)
                if ch.size > 0
            ]:
                fut.result()

    indptr = np.empty(num_src + 1, dtype=np.int64)
    indptr[0] = 0
    np.cumsum(counts, out=indptr[1:])
    cols = np.concatenate([c for c in row_cols if c is not None])
    vals = np.concatenate([v for v in row_vals if v is not None])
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
    bg = _ensure_compact_graph(csgraph, directed=directed, unweighted=unweighted)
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
    bg = _ensure_compact_graph(csgraph, directed=directed, unweighted=unweighted)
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
