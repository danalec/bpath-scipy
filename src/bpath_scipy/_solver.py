"""Drop-in SciPy csgraph.{dijkstra, shortest_path, johnson}, k_nearest_csr, and P2P helpers."""

from __future__ import annotations

import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import bpath_py
import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import NegativeCycleError
from scipy.sparse.csgraph import _shortest_path as _scipy_sp

from ._convert import BPathCSGraph, _compile_graph, _CompiledGraph, _normalize_to_csr

_ORIG_SCIPY_DIJKSTRA = _scipy_sp.dijkstra
_ORIG_SCIPY_SHORTEST_PATH = _scipy_sp.shortest_path
_ORIG_SCIPY_JOHNSON = _scipy_sp.johnson
_SCIPY_NO_PRED = np.int32(-9999)
_TLS = threading.local()


def _get_ws(workspace: bpath_py.Workspace | None) -> bpath_py.Workspace:
    if workspace is not None:
        return workspace
    ws = getattr(_TLS, "ws", None)
    if ws is None:
        ws = bpath_py.Workspace()
        _TLS.ws = ws
    return ws


def _get_compact_ws(workspace: bpath_py.CompactWorkspace | None) -> bpath_py.CompactWorkspace:
    if workspace is not None:
        return workspace
    cws = getattr(_TLS, "cws", None)
    if cws is None:
        cws = bpath_py.CompactWorkspace()
        _TLS.cws = cws
    return cws


def clear_workspace() -> None:
    """Release the current thread's cached ``bpath`` workspaces."""
    if hasattr(_TLS, "ws"):
        del _TLS.ws
    if hasattr(_TLS, "cws"):
        del _TLS.cws


def _u32_to_scipy_i32_inplace(buf_u32: np.ndarray) -> np.ndarray:
    arr_i32 = buf_u32.view(np.int32)
    arr_i32[arr_i32 == -1] = _SCIPY_NO_PRED
    return arr_i32


def _normalize_endpoint(v: int, n: int) -> int:
    iv = int(v)
    if iv < 0:
        iv += n
    if iv < 0 or iv >= n:
        raise ValueError(f"endpoint {v} out of bounds for graph of size {n}")
    return iv


def _normalize_indices(indices, n: int) -> tuple[np.ndarray, tuple[int, ...], bool]:
    if indices is None:
        return np.arange(n, dtype=np.uint32), (n,), False

    arr = np.asarray(indices)
    is_scalar = arr.ndim == 0
    orig_shape = arr.shape
    if arr.size == 0:
        return np.empty(0, dtype=np.uint32), orig_shape, False

    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError("indices must be integer-valued")

    flat_i64 = arr.astype(np.int64, copy=False).ravel()
    wrapped = np.where(flat_i64 < 0, flat_i64 + n, flat_i64)
    if np.any((wrapped < 0) | (wrapped >= n)):
        bad = int(flat_i64[(wrapped < 0) | (wrapped >= n)][0])
        raise ValueError(f"index {bad} is out of bounds for graph of size {n}")
    return wrapped.astype(np.uint32), orig_shape, is_scalar


def _run_single_source_into(
    graph: bpath_py.CsrGraph,
    src: int,
    *,
    limit: float,
    return_predecessors: bool,
    executor: str,
    kernel: str,
    d_row: np.ndarray,
    pr_row_u32: np.ndarray | None,
    ws: bpath_py.Workspace,
) -> None:
    if math.isfinite(limit):
        hits = graph.query_sparse(
            [int(src)],
            budget=limit,
            executor=executor,
            kernel=kernel,
            workspace=ws,
            as_numpy=True,
        )
        d_row.fill(np.inf)
        if hits.nodes.size > 0:
            d_row[hits.nodes] = hits.distances
        if pr_row_u32 is not None:
            pr_i32 = pr_row_u32.view(np.int32)
            pr_i32.fill(_SCIPY_NO_PRED)
            if hits.nodes.size > 0:
                pr_i32[hits.nodes] = _u32_to_scipy_i32_inplace(hits.predecessors)
    else:
        graph.solve(
            [int(src)],
            budget=math.inf,
            executor=executor,
            kernel=kernel,
            d_out=d_row,
            pr_out=pr_row_u32,
            return_pred=return_predecessors,
            workspace=ws,
            as_numpy=True,
        )
        if pr_row_u32 is not None:
            _u32_to_scipy_i32_inplace(pr_row_u32)


def _solve_batch_dense(
    graph: bpath_py.CsrGraph,
    flat_idx: np.ndarray,
    *,
    limit_f: float,
    return_predecessors: bool,
    workers: int,
    executor: str,
    kernel: str,
    workspace: bpath_py.Workspace | None,
    d_out: np.ndarray,
    pr_out_u32: np.ndarray | None,
) -> None:
    num_src = int(flat_idx.size)
    if num_src == 0:
        return
    n_workers = (os.cpu_count() or 1) if workers < 0 else max(1, int(workers))

    # Fast path: single-source call uses the thread-local Workspace directly.
    if num_src == 1:
        _run_single_source_into(
            graph,
            int(flat_idx[0]),
            limit=limit_f,
            return_predecessors=return_predecessors,
            executor=executor,
            kernel=kernel,
            d_row=d_out[0],
            pr_row_u32=pr_out_u32[0] if pr_out_u32 is not None else None,
            ws=_get_ws(workspace),
        )
        return

    # Native C99 pthreads/Win32 dynamic work-stealing batch solver (zero Python loop).
    if hasattr(graph, "solve_batch"):
        graph.solve_batch(
            flat_idx,
            budget=limit_f,
            executor=executor,
            kernel=kernel,
            workers=n_workers,
            no_pred_sentinel=-9999,
            d_out=d_out,
            pr_out=pr_out_u32.view(np.int32) if pr_out_u32 is not None else None,
            return_pred=return_predecessors,
        )
        return

    if n_workers == 1:
        ws = _get_ws(workspace)
        for i in range(num_src):
            _run_single_source_into(
                graph,
                int(flat_idx[i]),
                limit=limit_f,
                return_predecessors=return_predecessors,
                executor=executor,
                kernel=kernel,
                d_row=d_out[i],
                pr_row_u32=pr_out_u32[i] if pr_out_u32 is not None else None,
                ws=ws,
            )
        return

    actual_workers = min(n_workers, num_src)
    chunks = np.array_split(np.arange(num_src), actual_workers)

    def _worker(row_indices: np.ndarray) -> None:
        local_ws = _get_ws(None)
        for idx in row_indices:
            k = int(idx)
            _run_single_source_into(
                graph,
                int(flat_idx[k]),
                limit=limit_f,
                return_predecessors=return_predecessors,
                executor=executor,
                kernel=kernel,
                d_row=d_out[k],
                pr_row_u32=pr_out_u32[k] if pr_out_u32 is not None else None,
                ws=local_ws,
            )

    with ThreadPoolExecutor(max_workers=actual_workers) as pool:
        for fut in [pool.submit(_worker, ch) for ch in chunks if ch.size > 0]:
            fut.result()


def _dijkstra_compiled(
    compiled: _CompiledGraph,
    *,
    indices,
    return_predecessors: bool,
    limit_f: float,
    min_only: bool,
    workers: int,
    executor: str,
    kernel: str,
    workspace: bpath_py.Workspace | None,
):
    n = compiled.num_nodes
    graph = compiled.graph
    assert graph is not None
    flat_idx, orig_shape, is_scalar = _normalize_indices(indices, n)

    if min_only:
        if n == 0 or flat_idx.size == 0:
            dist = np.full(n, np.inf, dtype=np.float64)
            if return_predecessors:
                empty = np.full(n, _SCIPY_NO_PRED, dtype=np.int32)
                return dist, empty.copy(), empty
            return dist

        unique_seeds = np.unique(flat_idx)
        ws = _get_ws(workspace)

        if math.isfinite(limit_f):
            hits = graph.query_sparse(
                unique_seeds,
                budget=limit_f,
                executor=executor,
                kernel=kernel,
                workspace=ws,
                as_numpy=True,
            )
            dist = np.full(n, np.inf, dtype=np.float64)
            if hits.nodes.size > 0:
                dist[hits.nodes] = hits.distances
            if not return_predecessors:
                return dist
            pred = np.full(n, _SCIPY_NO_PRED, dtype=np.int32)
            srcs = np.full(n, _SCIPY_NO_PRED, dtype=np.int32)
            if hits.nodes.size > 0:
                pred[hits.nodes] = _u32_to_scipy_i32_inplace(hits.predecessors)
                srcs[hits.nodes] = _u32_to_scipy_i32_inplace(hits.roots)
            return dist, pred, srcs

        dist = np.empty(n, dtype=np.float64)
        pr_u32 = np.empty(n, dtype=np.uint32) if return_predecessors else None
        rt_u32 = np.empty(n, dtype=np.uint32) if return_predecessors else None
        graph.solve(
            unique_seeds,
            budget=math.inf,
            executor=executor,
            kernel=kernel,
            d_out=dist,
            pr_out=pr_u32,
            root_out=rt_u32,
            return_pred=return_predecessors,
            return_root=return_predecessors,
            workspace=ws,
            as_numpy=True,
        )
        if not return_predecessors:
            return dist
        assert pr_u32 is not None and rt_u32 is not None
        return (
            dist,
            _u32_to_scipy_i32_inplace(pr_u32),
            _u32_to_scipy_i32_inplace(rt_u32),
        )

    num_src = int(flat_idx.size)
    if num_src == 0:
        out_shape = (*orig_shape, n)
        dist = np.empty(out_shape, dtype=np.float64)
        if return_predecessors:
            return dist, np.empty(out_shape, dtype=np.int32)
        return dist

    if is_scalar:
        ws = _get_ws(workspace)
        dist = np.empty(n, dtype=np.float64)
        pr_u32 = np.empty(n, dtype=np.uint32) if return_predecessors else None
        _run_single_source_into(
            graph,
            int(flat_idx[0]),
            limit=limit_f,
            return_predecessors=return_predecessors,
            executor=executor,
            kernel=kernel,
            d_row=dist,
            pr_row_u32=pr_u32,
            ws=ws,
        )
        if return_predecessors:
            assert pr_u32 is not None
            return dist, pr_u32.view(np.int32)
        return dist

    dist_2d = np.empty((num_src, n), dtype=np.float64)
    pred_2d_u32 = np.empty((num_src, n), dtype=np.uint32) if return_predecessors else None
    _solve_batch_dense(
        graph,
        flat_idx,
        limit_f=limit_f,
        return_predecessors=return_predecessors,
        workers=workers,
        executor=executor,
        kernel=kernel,
        workspace=workspace,
        d_out=dist_2d,
        pr_out_u32=pred_2d_u32,
    )

    out_shape = (*orig_shape, n)
    dist_out = dist_2d.reshape(out_shape)
    if return_predecessors:
        assert pred_2d_u32 is not None
        return dist_out, pred_2d_u32.view(np.int32).reshape(out_shape)
    return dist_out


def dijkstra(
    csgraph,
    directed: bool = True,
    indices=None,
    return_predecessors: bool = False,
    unweighted: bool = False,
    limit: float = np.inf,
    min_only: bool = False,
    *,
    workers: int = 1,
    executor: str = "auto",
    kernel: str = "auto",
    workspace: bpath_py.Workspace | None = None,
    cache: bool = False,
):
    """Drop-in replacement for ``scipy.sparse.csgraph.dijkstra`` powered by ``bpath``."""
    limit_f = float(limit)
    if math.isnan(limit_f):
        limit_f = 0.0
    elif limit_f < 0.0:
        raise ValueError("limit must be >= 0")

    compiled = _compile_graph(csgraph, directed=directed, unweighted=unweighted, use_cache=cache)
    if compiled.has_negative:
        return _ORIG_SCIPY_DIJKSTRA(
            csgraph,
            directed=directed,
            indices=indices,
            return_predecessors=return_predecessors,
            unweighted=unweighted,
            limit=limit_f,
            min_only=min_only,
        )

    return _dijkstra_compiled(
        compiled,
        indices=indices,
        return_predecessors=return_predecessors,
        limit_f=limit_f,
        min_only=min_only,
        workers=workers,
        executor=executor,
        kernel=kernel,
        workspace=workspace,
    )


def _bellman_ford_potentials(u: np.ndarray, v: np.ndarray, w: np.ndarray, n: int) -> np.ndarray:
    """Compute Johnson vertex potentials ``h`` or raise ``NegativeCycleError``."""
    h = np.zeros(n, dtype=np.float64)
    if n == 0 or w.size == 0:
        return h

    active = np.ones(n, dtype=bool)
    for step in range(n):
        edge_mask = active[u]
        if not bool(np.any(edge_mask)):
            return h
        u_act = u[edge_mask]
        v_act = v[edge_mask]
        cand = h[u_act] + w[edge_mask]
        next_h = h.copy()
        np.minimum.at(next_h, v_act, cand)
        tol = 1e-13 * np.maximum(1.0, np.abs(h))
        improved = next_h < (h - tol)
        if not bool(np.any(improved)):
            return h
        if step == n - 1:
            raise NegativeCycleError("Negative cycle detected in graph")
        h = next_h
        active = improved
    return h


def johnson(
    csgraph,
    directed: bool = True,
    indices=None,
    return_predecessors: bool = False,
    unweighted: bool = False,
    *,
    workers: int = 1,
    executor: str = "auto",
    kernel: str = "auto",
    workspace: bpath_py.Workspace | None = None,
    cache: bool = False,
):
    """Drop-in replacement for ``scipy.sparse.csgraph.johnson`` supporting negative weights.

    Runs zero-overhead ``bpath`` directly when all weights are non-negative, or
    reweights via active-frontier Bellman-Ford potentials + native C99 multi-threaded
    ``bpath`` (``radix16``) when negative edge weights are present.
    """
    compiled = _compile_graph(csgraph, directed=directed, unweighted=unweighted, use_cache=cache)
    if not compiled.has_negative:
        return _dijkstra_compiled(
            compiled,
            indices=indices,
            return_predecessors=return_predecessors,
            limit_f=math.inf,
            min_only=False,
            workers=workers,
            executor=executor,
            kernel=kernel,
            workspace=workspace,
        )

    csr, _ = _normalize_to_csr(csgraph, directed=directed, unweighted=False)
    n = int(csr.shape[0])
    flat_idx, orig_shape, is_scalar = _normalize_indices(indices, n)

    rows = np.repeat(np.arange(n, dtype=np.int32), np.diff(csr.indptr))
    cols = np.asarray(csr.indices, dtype=np.int32)
    vals = np.asarray(csr.data, dtype=np.float64)

    if not directed and rows.size > 0:
        # Undirected SciPy convention: undirected weight on {u, v} is min(G[u, v], G[v, u]).
        u_all = np.concatenate([rows, cols])
        v_all = np.concatenate([cols, rows])
        w_all = np.concatenate([vals, vals])
        order = np.lexsort((w_all, v_all, u_all))
        u_s, v_s, w_s = u_all[order], v_all[order], w_all[order]
        first = np.empty(u_s.size, dtype=bool)
        first[0] = True
        first[1:] = (u_s[1:] != u_s[:-1]) | (v_s[1:] != v_s[:-1])
        u_eff, v_eff, w_eff = u_s[first], v_s[first], w_s[first]
    else:
        u_eff, v_eff, w_eff = rows, cols, vals

    h = _bellman_ford_potentials(u_eff, v_eff, w_eff, n)

    if flat_idx.size == 0:
        out_shape = (*orig_shape, n)
        dist = np.empty(out_shape, dtype=np.float64)
        return (dist, np.empty(out_shape, dtype=np.int32)) if return_predecessors else dist

    w_rew = np.maximum(0.0, w_eff + h[u_eff] - h[v_eff])
    if directed:
        bp_rew = bpath_py.CsrGraph.from_csr(
            n,
            np.ascontiguousarray(csr.indptr),
            np.ascontiguousarray(csr.indices),
            np.ascontiguousarray(w_rew, dtype=np.float64),
        )
    else:
        bp_rew = bpath_py.CsrGraph.from_edges(
            n,
            np.ascontiguousarray(u_eff, dtype=np.uint32),
            np.ascontiguousarray(v_eff, dtype=np.uint32),
            np.ascontiguousarray(w_rew, dtype=np.float64),
            directed=True,
        )

    num_src = int(flat_idx.size)
    dist_2d = np.empty((num_src, n), dtype=np.float64)
    pred_2d_u32 = np.empty((num_src, n), dtype=np.uint32) if return_predecessors else None
    _solve_batch_dense(
        bp_rew,
        flat_idx,
        limit_f=math.inf,
        return_predecessors=return_predecessors,
        workers=workers,
        executor=executor,
        kernel=kernel,
        workspace=workspace,
        d_out=dist_2d,
        pr_out_u32=pred_2d_u32,
    )

    # Undo Johnson potential shift d(s, v) = d_tilde(s, v) - h[s] + h[v] on finite entries.
    shift = h[None, :] - h[flat_idx][:, None]
    finite = np.isfinite(dist_2d)
    dist_2d[finite] += shift[finite]

    if is_scalar:
        d_1d = dist_2d[0]
        if return_predecessors:
            assert pred_2d_u32 is not None
            return d_1d, pred_2d_u32[0].view(np.int32)
        return d_1d

    out_shape = (*orig_shape, n)
    dist_out = dist_2d.reshape(out_shape)
    if return_predecessors:
        assert pred_2d_u32 is not None
        return dist_out, pred_2d_u32.view(np.int32).reshape(out_shape)
    return dist_out


def shortest_path(
    csgraph,
    method: str = "auto",
    directed: bool = True,
    return_predecessors: bool = False,
    unweighted: bool = False,
    overwrite: bool = False,
    indices=None,
    *,
    workers: int = 1,
    executor: str = "auto",
    kernel: str = "auto",
    workspace: bpath_py.Workspace | None = None,
    cache: bool = False,
):
    """Drop-in replacement for ``scipy.sparse.csgraph.shortest_path``."""
    m = method.upper() if isinstance(method, str) else method
    if m == "J":
        return johnson(
            csgraph,
            directed=directed,
            indices=indices,
            return_predecessors=return_predecessors,
            unweighted=unweighted,
            workers=workers,
            executor=executor,
            kernel=kernel,
            workspace=workspace,
            cache=cache,
        )
    if m not in ("AUTO", "D"):
        raw = csgraph._csr_source if isinstance(csgraph, BPathCSGraph) else csgraph
        return _ORIG_SCIPY_SHORTEST_PATH(
            raw,
            method=method,
            directed=directed,
            return_predecessors=return_predecessors,
            unweighted=unweighted,
            overwrite=overwrite,
            indices=indices,
        )

    compiled = _compile_graph(csgraph, directed=directed, unweighted=unweighted, use_cache=cache)
    if compiled.has_negative:
        if m == "AUTO":
            return johnson(
                csgraph,
                directed=directed,
                indices=indices,
                return_predecessors=return_predecessors,
                unweighted=unweighted,
                workers=workers,
                executor=executor,
                kernel=kernel,
                workspace=workspace,
                cache=cache,
            )
        return _ORIG_SCIPY_SHORTEST_PATH(
            csgraph,
            method=method,
            directed=directed,
            return_predecessors=return_predecessors,
            unweighted=unweighted,
            overwrite=overwrite,
            indices=indices,
        )

    return _dijkstra_compiled(
        compiled,
        indices=indices,
        return_predecessors=return_predecessors,
        limit_f=math.inf,
        min_only=False,
        workers=workers,
        executor=executor,
        kernel=kernel,
        workspace=workspace,
    )


def _sparse_csr_batch(
    compiled: _CompiledGraph,
    flat_idx: np.ndarray,
    *,
    limit_f: float,
    exclusive: bool,
    max_settled: int,
    keep_k: int,
    include_self: bool,
    workers: int,
    executor: str,
    kernel: str,
    workspace: bpath_py.Workspace | None,
) -> sp.csr_array:
    n = compiled.num_nodes
    graph = compiled.graph
    assert graph is not None
    num_src = int(flat_idx.size)
    if num_src == 0:
        return sp.csr_array((0, n), dtype=np.float64)

    if num_src == 1:
        src = int(flat_idx[0])
        hits = graph.query_sparse(
            [src],
            budget=limit_f,
            exclusive=exclusive,
            max_settled=max_settled,
            executor=executor,
            kernel=kernel,
            workspace=_get_ws(workspace),
            as_numpy=True,
        )
        nodes = hits.nodes
        dists = hits.distances
        if not include_self:
            mask = nodes != src
            nodes = nodes[mask]
            dists = dists[mask]
        if keep_k > 0 and nodes.size > keep_k:
            nodes = nodes[:keep_k]
            dists = dists[:keep_k]
        order = np.argsort(nodes)
        cols = nodes[order].astype(np.int32, copy=False)
        vals = dists[order]
        indptr = np.array([0, int(cols.size)], dtype=np.int64)
        out = sp.csr_array((vals, cols, indptr), shape=(1, n), dtype=np.float64)
        out._has_sorted_indices = True
        out._has_canonical_format = True
        return out

    n_workers = (os.cpu_count() or 1) if workers < 0 else max(1, int(workers))
    if hasattr(graph, "query_sparse_csr_buffers"):
        indptr, cols, vals = graph.query_sparse_csr_buffers(
            flat_idx,
            budget=limit_f,
            exclusive=exclusive,
            max_settled=max_settled,
            keep_k=keep_k,
            include_self=include_self,
            executor=executor,
            kernel=kernel,
            workers=n_workers,
        )
        out = sp.csr_array((vals, cols, indptr), shape=(num_src, n), dtype=np.float64)
        out._has_sorted_indices = True
        out._has_canonical_format = True
        return out

    ws = _get_ws(workspace)
    indptr_list = [0]
    col_chunks: list[np.ndarray] = []
    val_chunks: list[np.ndarray] = []
    for i in range(num_src):
        src = int(flat_idx[i])
        hits = graph.query_sparse(
            [src],
            budget=limit_f,
            exclusive=exclusive,
            max_settled=max_settled,
            executor=executor,
            kernel=kernel,
            workspace=ws,
            as_numpy=True,
        )
        nodes = hits.nodes
        dists = hits.distances
        if not include_self:
            mask = nodes != src
            nodes = nodes[mask]
            dists = dists[mask]
        if keep_k > 0 and nodes.size > keep_k:
            nodes = nodes[:keep_k]
            dists = dists[:keep_k]
        col_chunks.append(nodes.astype(np.int32, copy=False))
        val_chunks.append(dists)
        indptr_list.append(indptr_list[-1] + int(nodes.size))

    out = sp.csr_array(
        (
            np.concatenate(val_chunks),
            np.concatenate(col_chunks),
            np.asarray(indptr_list, dtype=np.int64),
        ),
        shape=(num_src, n),
        dtype=np.float64,
    )
    out.sort_indices()
    return out


def sparse_dijkstra(
    csgraph,
    indices,
    *,
    directed: bool = True,
    unweighted: bool = False,
    limit: float = np.inf,
    max_settled: int = 0,
    exclusive: bool = False,
    workers: int = 1,
    executor: str = "auto",
    kernel: str = "auto",
    workspace: bpath_py.Workspace | None = None,
    cache: bool = False,
) -> sp.csr_array:
    """Sublinear bounded / k-NN Dijkstra returning a ``scipy.sparse.csr_array``."""
    limit_f = float(limit)
    if math.isnan(limit_f):
        limit_f = 0.0
    elif limit_f < 0.0:
        raise ValueError("limit must be >= 0")
    if max_settled < 0:
        raise ValueError("max_settled must be >= 0")

    compiled = _compile_graph(csgraph, directed=directed, unweighted=unweighted, use_cache=cache)
    if compiled.has_negative:
        raise ValueError("sparse_dijkstra requires non-negative edge weights")

    flat_idx, _, _ = _normalize_indices(indices, compiled.num_nodes)
    return _sparse_csr_batch(
        compiled,
        flat_idx,
        limit_f=limit_f,
        exclusive=exclusive,
        max_settled=int(max_settled),
        keep_k=0,
        include_self=True,
        workers=workers,
        executor=executor,
        kernel=kernel,
        workspace=workspace,
    )


def k_nearest_csr(
    csgraph,
    k: int,
    indices=None,
    *,
    include_self: bool = False,
    directed: bool = True,
    unweighted: bool = False,
    limit: float = np.inf,
    workers: int = -1,
    executor: str = "auto",
    kernel: str = "auto",
    workspace: bpath_py.Workspace | None = None,
    cache: bool = False,
) -> sp.csr_array:
    """Build an exact sparse geodesic *k*-nearest-neighbor graph in ``O(N * k)`` RAM.

    Settles at most ``k`` nearest neighbors per source in C99 across ``workers``
    threads without ever allocating a dense ``(N, N)`` distance matrix.
    """
    k_int = int(k)
    if k_int < 0:
        raise ValueError("k must be >= 0")
    limit_f = float(limit)
    if limit_f < 0.0:
        raise ValueError("limit must be >= 0")

    compiled = _compile_graph(csgraph, directed=directed, unweighted=unweighted, use_cache=cache)
    if compiled.has_negative:
        raise ValueError("k_nearest_csr requires non-negative edge weights")

    n = compiled.num_nodes
    flat_idx, _, _ = _normalize_indices(indices, n)
    if k_int == 0 or flat_idx.size == 0:
        return sp.csr_array((flat_idx.size, n), dtype=np.float64)

    cap_settled = k_int if include_self else (k_int + 1)
    return _sparse_csr_batch(
        compiled,
        flat_idx,
        limit_f=limit_f,
        exclusive=False,
        max_settled=cap_settled,
        keep_k=k_int,
        include_self=include_self,
        workers=workers,
        executor=executor,
        kernel=kernel,
        workspace=workspace,
    )


def shortest_path_p2p(
    csgraph,
    start: int,
    goal: int,
    *,
    directed: bool = True,
    unweighted: bool = False,
    workspace: bpath_py.Workspace | None = None,
    cache: bool = False,
) -> tuple[float, np.ndarray] | None:
    """Zero-preprocessing generational point-to-point shortest path returning ``(dist, path)``."""
    compiled = _compile_graph(csgraph, directed=directed, unweighted=unweighted, use_cache=cache)
    if compiled.has_negative:
        raise ValueError("shortest_path_p2p requires non-negative edge weights")
    n = compiled.num_nodes
    assert compiled.graph is not None
    s = _normalize_endpoint(start, n)
    t = _normalize_endpoint(goal, n)
    return compiled.graph.shortest_path(s, t, workspace=_get_ws(workspace), as_numpy=True)


def reconstruct_path(predecessors: np.ndarray, start: int, goal: int) -> np.ndarray | None:
    """Reconstruct vertex path from a 1D or 2D SciPy ``int32`` predecessor array."""
    pr = np.asarray(predecessors)
    if pr.ndim == 2:
        row = pr[int(start)]
    elif pr.ndim == 1:
        row = pr
    else:
        raise ValueError(f"expected 1D or 2D predecessors array, got {pr.ndim}D")

    n = int(row.shape[0])
    s = _normalize_endpoint(start, n)
    t = _normalize_endpoint(goal, n)
    if s == t:
        return np.array([s], dtype=np.int32)

    path: list[int] = [t]
    cur = t
    for _ in range(n):
        nxt = int(row[cur])
        if nxt == -9999:
            return None
        path.append(nxt)
        if nxt == s:
            path.reverse()
            return np.asarray(path, dtype=np.int32)
        cur = nxt
    return None


def dijkstra_with_potentials(
    csgraph,
    indices,
    seed_potentials,
    *,
    directed: bool = True,
    unweighted: bool = False,
    limit: float = np.inf,
    return_predecessors: bool = False,
    executor: str = "auto",
    kernel: str = "auto",
    workspace: bpath_py.Workspace | None = None,
    cache: bool = False,
):
    """Multi-source Voronoi Dijkstra with signed initial potentials ``d_0``."""
    compiled = _compile_graph(csgraph, directed=directed, unweighted=unweighted, use_cache=cache)
    if compiled.has_negative:
        raise ValueError("dijkstra_with_potentials requires non-negative edge weights")

    n = compiled.num_nodes
    assert compiled.graph is not None
    flat_idx, _, _ = _normalize_indices(indices, n)
    pots = np.asarray(seed_potentials, dtype=np.float64).ravel()
    if pots.size != flat_idx.size:
        raise ValueError(
            f"seed_potentials length ({pots.size}) must match indices ({flat_idx.size})"
        )
    if pots.size > 0 and not bool(np.all(np.isfinite(pots))):
        raise ValueError("seed_potentials must be finite")
    if flat_idx.size == 0:
        dist = np.full(n, np.inf, dtype=np.float64)
        if return_predecessors:
            empty = np.full(n, _SCIPY_NO_PRED, dtype=np.int32)
            return dist, empty.copy(), empty
        return dist

    ws = _get_ws(workspace)
    dist = np.empty(n, dtype=np.float64)
    pr_u32 = np.empty(n, dtype=np.uint32) if return_predecessors else None
    rt_u32 = np.empty(n, dtype=np.uint32) if return_predecessors else None
    compiled.graph.solve(
        flat_idx,
        seed_d=pots,
        budget=float(limit),
        executor=executor,
        kernel=kernel,
        d_out=dist,
        pr_out=pr_u32,
        root_out=rt_u32,
        return_pred=return_predecessors,
        return_root=return_predecessors,
        workspace=ws,
        as_numpy=True,
    )
    if not return_predecessors:
        return dist
    assert pr_u32 is not None and rt_u32 is not None
    return dist, _u32_to_scipy_i32_inplace(pr_u32), _u32_to_scipy_i32_inplace(rt_u32)
