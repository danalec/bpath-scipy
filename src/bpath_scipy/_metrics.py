"""Constant-RAM streaming chunk iterator, iFUB exact diameter, and centrality metrics."""

from __future__ import annotations

import os
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import bpath_py
import numpy as np
import scipy.sparse as sp

from ._convert import (
    BPathCSGraph,
    _build_bpath_csr,
    _compile_graph,
    _CompiledGraph,
    _is_symmetric_csr,
    _normalize_to_csr,
    _transpose_csr,
)
from ._solver import _get_ws, _normalize_indices, _solve_batch_dense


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


def eccentricity(
    csgraph,
    indices=None,
    *,
    directed: bool = True,
    unweighted: bool = False,
    ignore_disconnected: bool = False,
    chunk_size: int = 256,
    workers: int = -1,
    cache: bool = False,
) -> np.ndarray | float:
    """Maximum shortest-path distance from each source (``inf`` if disconnected)."""
    compiled = _compile_graph(csgraph, directed=directed, unweighted=unweighted, use_cache=cache)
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


def _diameter_undirected_component(
    graph: bpath_py.CsrGraph,
    n: int,
    comp: np.ndarray,
    d_root_comp: np.ndarray,
    root_node: int,
    *,
    workers: int,
) -> float:
    """Exact triangle-inequality fringe-pruned diameter over one undirected component."""
    m_comp = int(comp.size)
    if m_comp <= 1:
        return 0.0

    n_workers = (os.cpu_count() or 1) if workers < 0 else max(1, int(workers))
    batch_cap = max(8, 2 * n_workers)
    if m_comp <= batch_cap:
        d_all = np.empty((m_comp, n), dtype=np.float64)
        _solve_batch_dense(
            graph,
            comp.astype(np.uint32, copy=False),
            limit_f=float("inf"),
            return_predecessors=False,
            workers=workers,
            executor="auto",
            kernel="auto",
            workspace=None,
            d_out=d_all,
            pr_out_u32=None,
        )
        return float(np.max(d_all[:, comp]))

    ecc_root = float(np.max(d_root_comp))
    lb = ecc_root
    ub = d_root_comp + ecc_root
    done = comp == root_node
    ub[done] = -1.0

    # Double-sweep seeds: furthest from root_node, then furthest from a1.
    a1_local = int(np.argmax(d_root_comp))
    a1_node = int(comp[a1_local])
    if not done[a1_local]:
        d_a1_full = np.empty((1, n), dtype=np.float64)
        _solve_batch_dense(
            graph,
            np.array([a1_node], dtype=np.uint32),
            limit_f=float("inf"),
            return_predecessors=False,
            workers=1,
            executor="auto",
            kernel="auto",
            workspace=None,
            d_out=d_a1_full,
            pr_out_u32=None,
        )
        d_a1 = d_a1_full[0, comp]
        ecc_a1 = float(np.max(d_a1))
        if ecc_a1 > lb:
            lb = ecc_a1
        ub = np.minimum(ub, d_a1 + ecc_a1)
        done[a1_local] = True
        ub[a1_local] = -1.0

        b1_local = int(np.argmax(d_a1))
        if not done[b1_local]:
            b1_node = int(comp[b1_local])
            d_b1_full = np.empty((1, n), dtype=np.float64)
            _solve_batch_dense(
                graph,
                np.array([b1_node], dtype=np.uint32),
                limit_f=float("inf"),
                return_predecessors=False,
                workers=1,
                executor="auto",
                kernel="auto",
                workspace=None,
                d_out=d_b1_full,
                pr_out_u32=None,
            )
            d_b1 = d_b1_full[0, comp]
            ecc_b1 = float(np.max(d_b1))
            if ecc_b1 > lb:
                lb = ecc_b1
            ub = np.minimum(ub, d_b1 + ecc_b1)
            done[b1_local] = True
            ub[b1_local] = -1.0

    d_batch = np.empty((batch_cap, n), dtype=np.float64)
    while True:
        cand_local = np.flatnonzero((~done) & (ub * (1.0 + 1e-13) > lb))
        if cand_local.size == 0:
            break
        k = min(int(cand_local.size), batch_cap)
        if cand_local.size > k:
            top_sel = np.argpartition(ub[cand_local], -k)[-k:]
            chosen_local = cand_local[top_sel]
        else:
            chosen_local = cand_local
        chosen_nodes = comp[chosen_local].astype(np.uint32, copy=False)
        d_slice = d_batch[:k]
        _solve_batch_dense(
            graph,
            chosen_nodes,
            limit_f=float("inf"),
            return_predecessors=False,
            workers=workers,
            executor="auto",
            kernel="auto",
            workspace=None,
            d_out=d_slice,
            pr_out_u32=None,
        )
        d_sub = d_slice[:, comp]
        ecc_sub = np.max(d_sub, axis=1)
        batch_max = float(np.max(ecc_sub))
        if batch_max > lb:
            lb = batch_max
        ub = np.minimum(ub, np.min(d_sub + ecc_sub[:, None], axis=0))
        done[chosen_local] = True
        ub[chosen_local] = -1.0

    return lb


def _diameter_streaming_exact(
    compiled: _CompiledGraph,
    *,
    ignore_disconnected: bool,
    chunk_size: int,
    workers: int,
) -> float:
    n = compiled.num_nodes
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


def graph_diameter(
    csgraph,
    *,
    directed: bool = True,
    unweighted: bool = False,
    ignore_disconnected: bool = False,
    method: str = "auto",
    chunk_size: int = 256,
    workers: int = -1,
    cache: bool = False,
) -> float:
    """Exact graph diameter via triangle-inequality fringe pruning (``ifub``) or streaming.

    ``method='auto'`` (or ``'ifub'``) uses double-sweep + exact triangle-inequality
    upper bounds ``ecc(v) <= d(v -> p) + ecc(p)`` to prune vertices that provably
    cannot exceed the incumbent lower bound, reducing real-world diameter queries
    from ``N`` SSSP solves to a few dozen while remaining 100% exact on arbitrary
    continuous ``float64`` weights. Pass ``method='exact'`` to force all-pairs streaming.
    """
    m = method.lower()
    if m not in ("auto", "ifub", "exact"):
        raise ValueError(f"Unknown diameter method {method!r}; expected 'auto', 'ifub', or 'exact'")

    compiled = _compile_graph(csgraph, directed=directed, unweighted=unweighted, use_cache=cache)
    if compiled.has_negative:
        raise ValueError("graph metrics require non-negative edge weights")
    n = compiled.num_nodes
    if n <= 1:
        return 0.0

    n_workers = (os.cpu_count() or 1) if workers < 0 else max(1, int(workers))
    if m == "exact" or n <= max(32, 2 * n_workers):
        return _diameter_streaming_exact(
            compiled,
            ignore_disconnected=ignore_disconnected,
            chunk_size=chunk_size,
            workers=workers,
        )

    assert compiled.graph is not None
    graph = compiled.graph

    if not directed:
        d0 = np.empty((1, n), dtype=np.float64)
        _solve_batch_dense(
            graph,
            np.array([0], dtype=np.uint32),
            limit_f=float("inf"),
            return_predecessors=False,
            workers=1,
            executor="auto",
            kernel="auto",
            workspace=None,
            d_out=d0,
            pr_out_u32=None,
        )
        row0 = d0[0]
        if np.all(np.isfinite(row0)):
            return _diameter_undirected_component(
                graph, n, np.arange(n, dtype=np.int32), row0, 0, workers=workers
            )
        if not ignore_disconnected:
            return float("inf")

        visited = np.zeros(n, dtype=bool)
        comp0 = np.flatnonzero(np.isfinite(row0)).astype(np.int32)
        visited[comp0] = True
        best = _diameter_undirected_component(graph, n, comp0, row0[comp0], 0, workers=workers)
        d_probe = np.empty((1, n), dtype=np.float64)
        while not bool(np.all(visited)):
            r = int(np.flatnonzero(~visited)[0])
            _solve_batch_dense(
                graph,
                np.array([r], dtype=np.uint32),
                limit_f=float("inf"),
                return_predecessors=False,
                workers=1,
                executor="auto",
                kernel="auto",
                workspace=None,
                d_out=d_probe,
                pr_out_u32=None,
            )
            comp = np.flatnonzero(np.isfinite(d_probe[0])).astype(np.int32)
            visited[comp] = True
            if comp.size > 1:
                c_diam = _diameter_undirected_component(
                    graph, n, comp, d_probe[0, comp], r, workers=workers
                )
                if c_diam > best:
                    best = c_diam
        return best

    # Directed graph: build reverse CSR to check strong connectivity & backward bounds d(v -> p).
    raw_src = csgraph._csr_source if isinstance(csgraph, BPathCSGraph) else csgraph
    csr_fwd, _ = _normalize_to_csr(raw_src, directed=True, unweighted=unweighted)
    if _is_symmetric_csr(csr_fwd, unweighted=unweighted):
        return graph_diameter(
            csr_fwd,
            directed=False,
            unweighted=unweighted,
            ignore_disconnected=ignore_disconnected,
            method="ifub",
            chunk_size=chunk_size,
            workers=workers,
            cache=cache,
        )

    rev_graph = _build_bpath_csr(_transpose_csr(csr_fwd), directed=True, unweighted=unweighted)
    d_fwd0 = np.empty((1, n), dtype=np.float64)
    d_bwd0 = np.empty((1, n), dtype=np.float64)
    _solve_batch_dense(
        graph,
        np.array([0], dtype=np.uint32),
        limit_f=float("inf"),
        return_predecessors=False,
        workers=1,
        executor="auto",
        kernel="auto",
        workspace=None,
        d_out=d_fwd0,
        pr_out_u32=None,
    )
    if not np.all(np.isfinite(d_fwd0[0])):
        if not ignore_disconnected:
            return float("inf")
        return _diameter_streaming_exact(
            compiled,
            ignore_disconnected=True,
            chunk_size=chunk_size,
            workers=workers,
        )

    _solve_batch_dense(
        rev_graph,
        np.array([0], dtype=np.uint32),
        limit_f=float("inf"),
        return_predecessors=False,
        workers=1,
        executor="auto",
        kernel="auto",
        workspace=None,
        d_out=d_bwd0,
        pr_out_u32=None,
    )
    if not np.all(np.isfinite(d_bwd0[0])):
        if not ignore_disconnected:
            return float("inf")
        return _diameter_streaming_exact(
            compiled,
            ignore_disconnected=True,
            chunk_size=chunk_size,
            workers=workers,
        )

    # Strongly connected directed graph: ecc_out(v) <= d(v -> p) + ecc_out(p).
    ecc0 = float(np.max(d_fwd0[0]))
    lb = ecc0
    ub = d_bwd0[0] + ecc0
    done = np.zeros(n, dtype=bool)
    done[0] = True
    ub[0] = -1.0

    batch_cap = max(8, 2 * n_workers)
    d_fwd_batch = np.empty((batch_cap, n), dtype=np.float64)
    d_bwd_batch = np.empty((batch_cap, n), dtype=np.float64)

    # Seed with the vertex having largest d(v -> 0) and vertex having largest d(0 -> v).
    init_pivots = np.unique([int(np.argmax(d_bwd0[0])), int(np.argmax(d_fwd0[0]))])
    init_pivots = init_pivots[~done[init_pivots]]
    if init_pivots.size > 0:
        kp = int(init_pivots.size)
        piv_u32 = init_pivots.astype(np.uint32)
        _solve_batch_dense(
            graph,
            piv_u32,
            limit_f=float("inf"),
            return_predecessors=False,
            workers=workers,
            executor="auto",
            kernel="auto",
            workspace=None,
            d_out=d_fwd_batch[:kp],
            pr_out_u32=None,
        )
        _solve_batch_dense(
            rev_graph,
            piv_u32,
            limit_f=float("inf"),
            return_predecessors=False,
            workers=workers,
            executor="auto",
            kernel="auto",
            workspace=None,
            d_out=d_bwd_batch[:kp],
            pr_out_u32=None,
        )
        ecc_p = np.max(d_fwd_batch[:kp], axis=1)
        lb = max(lb, float(np.max(ecc_p)))
        ub = np.minimum(ub, np.min(d_bwd_batch[:kp] + ecc_p[:, None], axis=0))
        done[init_pivots] = True
        ub[init_pivots] = -1.0

    while True:
        cand = np.flatnonzero((~done) & (ub * (1.0 + 1e-13) > lb))
        if cand.size == 0:
            break
        k = min(int(cand.size), batch_cap)
        if cand.size > k:
            chosen = cand[np.argpartition(ub[cand], -k)[-k:]]
        else:
            chosen = cand
        chosen_u32 = chosen.astype(np.uint32)
        _solve_batch_dense(
            graph,
            chosen_u32,
            limit_f=float("inf"),
            return_predecessors=False,
            workers=workers,
            executor="auto",
            kernel="auto",
            workspace=None,
            d_out=d_fwd_batch[:k],
            pr_out_u32=None,
        )
        ecc_c = np.max(d_fwd_batch[:k], axis=1)
        lb = max(lb, float(np.max(ecc_c)))
        done[chosen] = True
        ub[chosen] = -1.0
        # Only pay for backward SSSPs if candidates remain above the updated lower bound.
        if bool(np.any((~done) & (ub * (1.0 + 1e-13) > lb))):
            _solve_batch_dense(
                rev_graph,
                chosen_u32,
                limit_f=float("inf"),
                return_predecessors=False,
                workers=workers,
                executor="auto",
                kernel="auto",
                workspace=None,
                d_out=d_bwd_batch[:k],
                pr_out_u32=None,
            )
            ub = np.minimum(ub, np.min(d_bwd_batch[:k] + ecc_c[:, None], axis=0))

    return lb


def _compile_for_direction(
    csgraph,
    *,
    directed: bool,
    unweighted: bool,
    incoming: bool,
    cache: bool,
) -> _CompiledGraph:
    if incoming and directed:
        raw_src = csgraph._csr_source if isinstance(csgraph, BPathCSGraph) else csgraph
        csr_fwd, has_neg = _normalize_to_csr(raw_src, directed=True, unweighted=unweighted)
        if has_neg:
            raise ValueError("graph metrics require non-negative edge weights")
        t_csr = _transpose_csr(csr_fwd)
        return _CompiledGraph(
            graph=_build_bpath_csr(t_csr, directed=True, unweighted=unweighted),
            num_nodes=int(t_csr.shape[0]),
            directed=True,
            unweighted=unweighted,
            has_negative=False,
        )
    return _compile_graph(csgraph, directed=directed, unweighted=unweighted, use_cache=cache)


def closeness_centrality(
    csgraph,
    *,
    directed: bool = True,
    unweighted: bool = False,
    wf_improved: bool = True,
    incoming: bool = False,
    chunk_size: int = 256,
    workers: int = -1,
    cache: bool = False,
) -> np.ndarray:
    """Exact Wasserman-Faust closeness centrality in bounded ``O(chunk_size * N)`` RAM.

    Set ``incoming=True`` on directed graphs to match NetworkX's incoming-distance
    definition (summing ``d(v -> u)`` via an ``O(n + m)`` transpose).
    """
    compiled = _compile_for_direction(
        csgraph,
        directed=directed,
        unweighted=unweighted,
        incoming=incoming,
        cache=cache,
    )
    n = compiled.num_nodes
    if n <= 1:
        return np.zeros(n, dtype=np.float64)

    all_idx = np.arange(n, dtype=np.uint32)
    cc = np.zeros(n, dtype=np.float64)
    pos = 0
    for sub_idx, d_chunk in _iter_compiled_chunks(
        compiled, all_idx, chunk_size=chunk_size, workers=workers
    ):
        k = int(sub_idx.size)
        reach = np.isfinite(d_chunk)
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


def harmonic_centrality(
    csgraph,
    *,
    directed: bool = True,
    unweighted: bool = False,
    incoming: bool = False,
    normalized: bool = False,
    chunk_size: int = 256,
    workers: int = -1,
    cache: bool = False,
) -> np.ndarray:
    """Exact harmonic centrality ``sum_{v != u, d(u, v) > 0} 1 / d(u, v)`` in bounded RAM.

    Handles disconnected graphs naturally without Wasserman-Faust component scaling.
    Set ``normalized=True`` to divide by ``N - 1``.
    """
    compiled = _compile_for_direction(
        csgraph,
        directed=directed,
        unweighted=unweighted,
        incoming=incoming,
        cache=cache,
    )
    n = compiled.num_nodes
    if n <= 1:
        return np.zeros(n, dtype=np.float64)

    all_idx = np.arange(n, dtype=np.uint32)
    hc = np.zeros(n, dtype=np.float64)
    pos = 0
    for sub_idx, d_chunk in _iter_compiled_chunks(
        compiled, all_idx, chunk_size=chunk_size, workers=workers
    ):
        k = int(sub_idx.size)
        valid = np.isfinite(d_chunk) & (d_chunk > 0.0)
        # Mask self entries explicitly in case of zero-distance non-self neighbors
        rows_arange = np.arange(k)
        valid[rows_arange, sub_idx.astype(np.intp)] = False
        inv = np.zeros_like(d_chunk)
        inv[valid] = 1.0 / d_chunk[valid]
        hc[pos : pos + k] = np.sum(inv, axis=1)
        pos += k

    if normalized:
        hc /= float(n - 1)
    return hc


def _extract_adj_for_brandes(
    csgraph,
    *,
    directed: bool,
    unweighted: bool,
) -> tuple[sp.csr_matrix | sp.csr_array, np.ndarray, np.ndarray, np.ndarray]:
    raw_src = csgraph._csr_source if isinstance(csgraph, BPathCSGraph) else csgraph
    csr, has_neg = _normalize_to_csr(raw_src, directed=directed, unweighted=unweighted)
    if has_neg:
        raise ValueError("betweenness_centrality requires strictly positive edge weights")

    n = int(csr.shape[0])
    if csr.nnz > 0 and not unweighted and float(csr.data.min()) <= 0.0:
        raise ValueError("betweenness_centrality requires strictly positive edge weights (> 0)")

    if directed or _is_symmetric_csr(csr, unweighted=unweighted):
        indptr = np.ascontiguousarray(csr.indptr, dtype=np.int64)
        indices = np.ascontiguousarray(csr.indices, dtype=np.int32)
        weights = (
            np.ones(csr.nnz, dtype=np.float64)
            if unweighted
            else np.ascontiguousarray(csr.data, dtype=np.float64)
        )
        return csr, indptr, indices, weights

    # Asymmetric undirected CSR: effective weight on {u, v} is min(G[u, v], G[v, u]).
    rows = np.repeat(np.arange(n, dtype=np.int32), np.diff(csr.indptr))
    cols = np.asarray(csr.indices, dtype=np.int32)
    vals = (
        np.ones(csr.nnz, dtype=np.float64) if unweighted else np.asarray(csr.data, dtype=np.float64)
    )
    keep = rows != cols
    rows, cols, vals = rows[keep], cols[keep], vals[keep]
    u_all = np.concatenate([rows, cols])
    v_all = np.concatenate([cols, rows])
    w_all = np.concatenate([vals, vals])
    if u_all.size == 0:
        return (
            csr,
            np.zeros(n + 1, dtype=np.int64),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.float64),
        )
    order = np.lexsort((w_all, v_all, u_all))
    u_s, v_s, w_s = u_all[order], v_all[order], w_all[order]
    first = np.empty(u_s.size, dtype=bool)
    first[0] = True
    first[1:] = (u_s[1:] != u_s[:-1]) | (v_s[1:] != v_s[:-1])
    sym = sp.csr_array((w_s[first], (u_s[first], v_s[first])), shape=(n, n), dtype=np.float64)
    return (
        csr,
        np.ascontiguousarray(sym.indptr, dtype=np.int64),
        np.ascontiguousarray(sym.indices, dtype=np.int32),
        np.ascontiguousarray(sym.data, dtype=np.float64),
    )


def betweenness_centrality(
    csgraph,
    *,
    k: int | None = None,
    normalized: bool = True,
    endpoints: bool = False,
    directed: bool = True,
    unweighted: bool = False,
    limit: float = np.inf,
    seed: int | np.random.Generator | None = None,
    workers: int = -1,
    cache: bool = False,
) -> np.ndarray:
    """Exact (or ``k``-pivot sampled) parallel Brandes shortest-path betweenness centrality.

    Matches NetworkX's ``betweenness_centrality`` definition and normalization while
    using ``bpath``'s monotone ``query_sparse`` settled stream and deterministic
    fixed-tile parallel reduction (identical results across thread counts).
    """
    limit_f = float(limit)
    if limit_f < 0.0:
        raise ValueError("limit must be >= 0")

    _, indptr, indices, weights = _extract_adj_for_brandes(
        csgraph, directed=directed, unweighted=unweighted
    )
    compiled = _compile_graph(csgraph, directed=directed, unweighted=unweighted, use_cache=cache)
    n = compiled.num_nodes
    if n == 0:
        return np.empty(0, dtype=np.float64)

    if k is None or int(k) >= n:
        sources = np.arange(n, dtype=np.uint32)
    else:
        k_int = int(k)
        if k_int <= 0:
            raise ValueError("k must be >= 1 when specified")
        rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
        sources = np.sort(rng.choice(n, size=k_int, replace=False)).astype(np.uint32)

    assert compiled.graph is not None
    graph = compiled.graph
    n_workers = (os.cpu_count() or 1) if workers < 0 else max(1, int(workers))

    # Native C99 Brandes fast path when bpath-py v0.3+ is installed.
    if hasattr(graph, "brandes_betweenness"):
        bc = graph.brandes_betweenness(
            sources,
            indptr,
            indices,
            weights,
            budget=limit_f,
            endpoints=bool(endpoints),
            workers=n_workers,
        )
    else:
        num_src = int(sources.size)
        actual_w = min(n_workers, max(1, num_src))
        tiles = [ch for ch in np.array_split(sources, actual_w) if ch.size > 0]

        def _brandes_tile(tile_srcs: np.ndarray) -> np.ndarray:
            local_ws = _get_ws(None)
            local_bc = np.zeros(n, dtype=np.float64)
            dist = np.full(n, np.inf, dtype=np.float64)
            sigma = np.zeros(n, dtype=np.float64)
            delta = np.zeros(n, dtype=np.float64)
            ind_l = indptr.tolist()
            col_l = indices.tolist()
            w_l = weights.tolist()

            for s_u32 in tile_srcs:
                s = int(s_u32)
                hits = graph.query_sparse([s], budget=limit_f, workspace=local_ws, as_numpy=True)
                settled = hits.nodes.tolist()
                dists = hits.distances.tolist()
                m_set = len(settled)
                if m_set <= 1:
                    continue

                preds: dict[int, list[int]] = {}
                for idx_i in range(m_set):
                    v_id = settled[idx_i]
                    dist[v_id] = dists[idx_i]
                    sigma[v_id] = 0.0
                    delta[v_id] = 0.0
                    preds[v_id] = []
                sigma[s] = 1.0

                for u in settled:
                    du = dist[u]
                    su = sigma[u]
                    if su == 0.0:
                        continue
                    for p in range(ind_l[u], ind_l[u + 1]):
                        v = col_l[p]
                        dv = dist[v]
                        if dv < float("inf"):
                            cand = du + w_l[p]
                            tol = 1e-12 * (1.0 if dv < 1.0 else dv)
                            if abs(cand - dv) <= tol:
                                sigma[v] += su
                                preds[v].append(u)

                if endpoints:
                    local_bc[s] += float(m_set - 1)
                for idx_i in range(m_set - 1, -1, -1):
                    w_node = settled[idx_i]
                    sw = sigma[w_node]
                    if sw > 0.0:
                        coeff = (1.0 + delta[w_node]) / sw
                        for v_pred in preds[w_node]:
                            delta[v_pred] += sigma[v_pred] * coeff
                    if w_node != s:
                        local_bc[w_node] += delta[w_node] + (1.0 if endpoints else 0.0)

                for v_id in settled:
                    dist[v_id] = float("inf")

            return local_bc

        if len(tiles) <= 1:
            bc = _brandes_tile(sources)
        else:
            with ThreadPoolExecutor(max_workers=len(tiles)) as pool:
                tile_results = list(pool.map(_brandes_tile, tiles))
            bc = np.zeros(n, dtype=np.float64)
            for part in tile_results:
                bc += part

    # Rescale matching NetworkX betweenness_centrality conventions.
    scale: float | None = None
    if normalized:
        denom = (n * (n - 1)) if endpoints else ((n - 1) * (n - 2))
        if denom <= 0:
            return np.zeros(n, dtype=np.float64)
        scale = 1.0 / float(denom)
    elif not directed:
        scale = 0.5

    if scale is not None:
        if sources.size > 0:
            scale *= float(n) / float(sources.size)
        bc *= scale
    elif sources.size > 0 and sources.size < n:
        bc *= float(n) / float(sources.size)

    return bc
