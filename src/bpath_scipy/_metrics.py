"""Constant-RAM streaming chunk iterator and multi-core whole-graph metrics."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from ._convert import _compile_graph
from ._solver import _normalize_indices, _solve_batch_dense


def dijkstra_chunks(
    csgraph,
    indices=None,
    *,
    chunk_size: int = 256,
    directed: bool = True,
    unweighted: bool = False,
    limit: float = np.inf,
    return_predecessors: bool = False,
    workers: int = -1,
    executor: str = "auto",
    kernel: str = "auto",
    copy_chunks: bool = True,
    cache: bool = False,
) -> Iterator[tuple]:
    """Stream shortest-path rows in bounded-RAM chunks of ``chunk_size`` sources.

    Yields ``(chunk_indices, dist_chunk)`` or ``(chunk_indices, dist_chunk, pred_chunk)``.
    Set ``copy_chunks=False`` to reuse one pre-allocated chunk buffer across iterations.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be >= 1")
    limit_f = float(limit)
    if limit_f < 0.0:
        raise ValueError("limit must be >= 0")

    compiled = _compile_graph(csgraph, directed=directed, unweighted=unweighted, use_cache=cache)
    if compiled.has_negative:
        raise ValueError("dijkstra_chunks requires non-negative edge weights")

    n = compiled.num_nodes
    assert compiled.graph is not None
    flat_idx, _, _ = _normalize_indices(indices, n)
    total = int(flat_idx.size)
    if total == 0:
        return

    buf_rows = min(int(chunk_size), total)
    dist_buf = np.empty((buf_rows, n), dtype=np.float64)
    pred_buf = np.empty((buf_rows, n), dtype=np.uint32) if return_predecessors else None

    for start in range(0, total, buf_rows):
        stop = min(start + buf_rows, total)
        sub_idx = flat_idx[start:stop]
        rows = int(sub_idx.size)
        d_slice = dist_buf[:rows]
        p_slice = pred_buf[:rows] if pred_buf is not None else None

        _solve_batch_dense(
            compiled.graph,
            sub_idx,
            limit_f=limit_f,
            return_predecessors=return_predecessors,
            workers=workers,
            executor=executor,
            kernel=kernel,
            workspace=None,
            d_out=d_slice,
            pr_out_u32=p_slice,
        )

        d_yield = d_slice.copy() if copy_chunks else d_slice
        if return_predecessors:
            assert p_slice is not None
            p_i32 = p_slice.view(np.int32)
            yield sub_idx, d_yield, (p_i32.copy() if copy_chunks else p_i32)
        else:
            yield sub_idx, d_yield


def eccentricity(
    csgraph,
    indices=None,
    *,
    directed: bool = True,
    unweighted: bool = False,
    ignore_disconnected: bool = False,
    chunk_size: int = 256,
    workers: int = -1,
) -> np.ndarray | float:
    """Maximum shortest-path distance from each source (``inf`` if disconnected)."""
    compiled = _compile_graph(csgraph, directed=directed, unweighted=unweighted, use_cache=False)
    n = compiled.num_nodes
    flat_idx, orig_shape, is_scalar = _normalize_indices(indices, n)
    out = np.empty(flat_idx.size, dtype=np.float64)
    pos = 0
    for sub_idx, d_chunk in _iter_compiled_chunks(
        compiled, flat_idx, chunk_size=chunk_size, workers=workers
    ):
        k = int(sub_idx.size)
        if ignore_disconnected:
            finite = np.where(np.isfinite(d_chunk), d_chunk, 0.0)
            out[pos : pos + k] = np.max(finite, axis=1)
        else:
            out[pos : pos + k] = np.max(d_chunk, axis=1)
        pos += k
    if is_scalar:
        return float(out[0])
    return out.reshape(orig_shape)


def _iter_compiled_chunks(compiled, flat_idx: np.ndarray, *, chunk_size: int, workers: int):
    if compiled.has_negative:
        raise ValueError("graph metrics require non-negative edge weights")
    n = compiled.num_nodes
    assert compiled.graph is not None
    total = int(flat_idx.size)
    if total == 0:
        return
    buf_rows = min(max(1, int(chunk_size)), total)
    dist_buf = np.empty((buf_rows, n), dtype=np.float64)
    for start in range(0, total, buf_rows):
        stop = min(start + buf_rows, total)
        sub_idx = flat_idx[start:stop]
        d_slice = dist_buf[: sub_idx.size]
        _solve_batch_dense(
            compiled.graph,
            sub_idx,
            limit_f=float("inf"),
            return_predecessors=False,
            workers=workers,
            executor="auto",
            kernel="auto",
            workspace=None,
            d_out=d_slice,
            pr_out_u32=None,
        )
        yield sub_idx, d_slice


def graph_diameter(
    csgraph,
    *,
    directed: bool = True,
    unweighted: bool = False,
    ignore_disconnected: bool = False,
    chunk_size: int = 256,
    workers: int = -1,
) -> float:
    """Exact graph diameter computed in constant ``O(chunk_size * N)`` RAM."""
    compiled = _compile_graph(csgraph, directed=directed, unweighted=unweighted, use_cache=False)
    n = compiled.num_nodes
    if n <= 1:
        return 0.0
    all_idx = np.arange(n, dtype=np.uint32)
    diam = 0.0
    for _, d_chunk in _iter_compiled_chunks(
        compiled, all_idx, chunk_size=chunk_size, workers=workers
    ):
        if ignore_disconnected:
            finite = np.where(np.isfinite(d_chunk), d_chunk, 0.0)
            row_max = float(np.max(finite))
        else:
            row_max = float(np.max(d_chunk))
            if not np.isfinite(row_max):
                return float("inf")
        if row_max > diam:
            diam = row_max
    return diam


def closeness_centrality(
    csgraph,
    *,
    directed: bool = True,
    unweighted: bool = False,
    wf_improved: bool = True,
    chunk_size: int = 256,
    workers: int = -1,
) -> np.ndarray:
    """Exact outgoing harmonic/Wasserman-Faust closeness centrality in bounded RAM.

    Computes ``(|R(u)| - 1) / sum_{v in R(u)} d(u, v)``, multiplied by
    ``(|R(u)| - 1) / (N - 1)`` when ``wf_improved=True`` (matching NetworkX).
    """
    compiled = _compile_graph(csgraph, directed=directed, unweighted=unweighted, use_cache=False)
    n = compiled.num_nodes
    if n <= 1:
        return np.zeros(n, dtype=np.float64)

    # Note: NetworkX defines closeness(v) via *incoming* shortest paths d(u -> v),
    # whereas outgoing closeness sums d(u -> v) along row u; transposing directed
    # graphs aligns with incoming closeness, while here we compute standard row-sum
    # closeness from each node u.
    all_idx = np.arange(n, dtype=np.uint32)
    cc = np.zeros(n, dtype=np.float64)
    pos = 0
    for sub_idx, d_chunk in _iter_compiled_chunks(
        compiled, all_idx, chunk_size=chunk_size, workers=workers
    ):
        k = int(sub_idx.size)
        reach = np.isfinite(d_chunk)
        # Count reachable excluding self
        cnt = np.sum(reach, axis=1).astype(np.float64) - 1.0
        tot = np.sum(np.where(reach, d_chunk, 0.0), axis=1)
        valid = (cnt > 0.0) & (tot > 0.0)
        vals = np.zeros(k, dtype=np.float64)
        vals[valid] = cnt[valid] / tot[valid]
        if wf_improved:
            vals[valid] *= cnt[valid] / float(n - 1)
        cc[pos : pos + k] = vals
        pos += k
    return cc
