#!/usr/bin/env python3
"""Benchmark bpath-scipy vs scipy.sparse.csgraph across real-world-scale regimes.

Run on bare-metal Linux (never inside WSL2), e.g.:
    python3 tools/bench_scipy.py --out results/bpath_scipy_bench.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import scipy
import scipy.sparse as sp
import scipy.sparse.csgraph as csg

import bpath_scipy


def make_grid_csr(rows: int, cols: int, *, integer: bool, seed: int = 42) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    n = rows * cols
    idx = np.arange(n, dtype=np.int32).reshape(rows, cols)

    h_u = idx[:, :-1].ravel()
    h_v = idx[:, 1:].ravel()
    v_u = idx[:-1, :].ravel()
    v_v = idx[1:, :].ravel()

    u = np.concatenate([h_u, h_v, v_u, v_v])
    v = np.concatenate([h_v, h_u, v_v, v_u])
    m = u.size
    w = (
        rng.integers(1, 101, size=m).astype(np.float64)
        if integer
        else rng.uniform(0.01, 100.0, size=m)
    )
    mat = sp.csr_matrix((w, (u, v)), shape=(n, n), dtype=np.float64)
    mat.sum_duplicates()
    return mat


def make_random_csr(
    n: int, avg_deg: int = 5, *, integer: bool = False, seed: int = 7
) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    m = n * avg_deg
    u = rng.integers(0, n, size=m, dtype=np.int32)
    v = rng.integers(0, n, size=m, dtype=np.int32)
    w = (
        rng.integers(1, 101, size=m).astype(np.float64)
        if integer
        else rng.uniform(0.01, 100.0, size=m)
    )
    mat = sp.csr_matrix((w, (u, v)), shape=(n, n), dtype=np.float64)
    mat.sum_duplicates()
    return mat


def make_negative_cycle_free_csr(n: int, avg_deg: int = 5, *, seed: int = 101) -> sp.csr_matrix:
    """Directed graph with ~35% negative weights and zero negative cycles via potential shift."""
    rng = np.random.default_rng(seed)
    m = n * avg_deg
    u = rng.integers(0, n, size=m, dtype=np.int32)
    v = rng.integers(0, n, size=m, dtype=np.int32)
    keep = u != v
    u, v = u[keep], v[keep]
    # Unique directed arcs via 64-bit key
    keys = u.astype(np.int64) * n + v.astype(np.int64)
    _, uniq_idx = np.unique(keys, return_index=True)
    u, v = u[uniq_idx], v[uniq_idx]
    pot = rng.uniform(-25.0, 25.0, size=n)
    base_w = rng.uniform(2.0, 40.0, size=u.size)
    w = base_w + pot[v] - pot[u]
    return sp.csr_matrix((w, (u, v)), shape=(n, n), dtype=np.float64)


def bench_median_ms(fn, reps: int = 5) -> float:
    fn()  # warmup
    times: list[float] = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(statistics.median(times))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    print(
        f"bpath-scipy {bpath_scipy.__version__} | kernel={bpath_scipy.detected_kernel()} "
        f"| scipy={scipy.__version__} | numpy={np.__version__} | reps={args.reps}"
    )

    grid_int = make_grid_csr(1000, 500, integer=True)
    grid_f64 = make_grid_csr(1000, 500, integer=False)
    rand_f64 = make_random_csr(200_000, avg_deg=5, integer=False)
    neg_20k = make_negative_cycle_free_csr(20_000, avg_deg=5)
    diam_2k = make_grid_csr(50, 50, integer=True, seed=91)

    bg_int = bpath_scipy.BPathCSGraph(grid_int)
    bg_f64 = bpath_scipy.BPathCSGraph(grid_f64)
    bg_rand = bpath_scipy.BPathCSGraph(rand_f64)
    ws = bpath_scipy.Workspace()
    cws = bpath_scipy.CompactWorkspace()

    rows_out: list[dict] = []

    def record(name: str, scipy_ms: float, bpath_ms: float, note: str = "") -> None:
        sp_x = scipy_ms / bpath_ms if bpath_ms > 0 else float("inf")
        rows_out.append(
            {
                "workload": name,
                "scipy_ms": round(scipy_ms, 4),
                "bpath_ms": round(bpath_ms, 4),
                "speedup": round(sp_x, 2),
                "note": note,
            }
        )
        msg = (
            f"  {name:<46s} scipy={scipy_ms:9.3f} ms  "
            f"bpath={bpath_ms:8.3f} ms  ({sp_x:7.2f}x) {note}"
        )
        print(msg)

    # 1. Single-source SSSP (500k integer road grid, one-shot & cached BPathCSGraph)
    t_sp = bench_median_ms(lambda: csg.dijkstra(grid_int, indices=0), args.reps)
    t_bp_one = bench_median_ms(lambda: bpath_scipy.dijkstra(grid_int, indices=0), args.reps)
    t_bp_pre = bench_median_ms(
        lambda: bpath_scipy.dijkstra(bg_int, indices=0, workspace=ws), args.reps
    )
    record("SSSP 500k int grid (one-shot CSR)", t_sp, t_bp_one, "includes CSR ingest")
    record("SSSP 500k int grid (BPathCSGraph)", t_sp, t_bp_pre, "zero-copy amortized")

    # 2. Single-source SSSP (500k continuous float64 grid)
    t_sp = bench_median_ms(lambda: csg.dijkstra(grid_f64, indices=0), args.reps)
    t_bp = bench_median_ms(lambda: bpath_scipy.dijkstra(bg_f64, indices=0, workspace=ws), args.reps)
    record("SSSP 500k float64 grid (BPathCSGraph)", t_sp, t_bp, "radix16 / dial2")

    # 3. Single-source SSSP (200k m=1M random float64)
    t_sp = bench_median_ms(lambda: csg.dijkstra(rand_f64, indices=0), args.reps)
    t_bp = bench_median_ms(
        lambda: bpath_scipy.dijkstra(bg_rand, indices=0, workspace=ws), args.reps
    )
    record("SSSP 200k random m=1M float64", t_sp, t_bp, "BPathCSGraph")

    # 4. Symmetric undirected SSSP (directed=False, zero arc doubling)
    bg_undir = bpath_scipy.BPathCSGraph(grid_int, directed=False)
    t_sp = bench_median_ms(lambda: csg.dijkstra(grid_int, directed=False, indices=0), args.reps)
    t_bp = bench_median_ms(
        lambda: bpath_scipy.dijkstra(bg_undir, directed=False, indices=0), args.reps
    )
    record("Undirected symmetric SSSP (500k grid)", t_sp, t_bp, "symmetric fast path")

    # 5. Multi-source Voronoi (min_only=True, 64 seeds, return_predecessors=True)
    seeds64 = np.linspace(0, 499_999, 64, dtype=np.int32)
    t_sp = bench_median_ms(
        lambda: csg.dijkstra(grid_int, indices=seeds64, return_predecessors=True, min_only=True),
        args.reps,
    )
    t_bp = bench_median_ms(
        lambda: bpath_scipy.dijkstra(
            bg_int, indices=seeds64, return_predecessors=True, min_only=True, workspace=ws
        ),
        args.reps,
    )
    record("Voronoi min_only=True 64 seeds (500k grid)", t_sp, t_bp, "3-tuple dist+pred+src")

    # 6. Bounded isochrone (limit=400 on 500k grid) — dense drop-in vs sparse_dijkstra
    t_sp = bench_median_ms(lambda: csg.dijkstra(grid_int, indices=250_250, limit=400.0), args.reps)
    t_bp_dense = bench_median_ms(
        lambda: bpath_scipy.dijkstra(bg_int, indices=250_250, limit=400.0, workspace=ws),
        args.reps,
    )
    t_bp_sparse = bench_median_ms(
        lambda: bpath_scipy.sparse_dijkstra(bg_int, [250_250], limit=400.0, workspace=ws),
        args.reps,
    )
    record("Isochrone limit=400 dense return (500k)", t_sp, t_bp_dense, "exact ndarray output")
    record("Isochrone limit=400 sparse_dijkstra (500k)", t_sp, t_bp_sparse, "returns csr_array")

    # 7. Native C99 multi-source batch (16 sources, 1T vs pthreads work-stealing)
    batch16 = np.linspace(0, 499_999, 16, dtype=np.int32)
    batch_reps = max(3, args.reps - 2)
    t_sp = bench_median_ms(lambda: csg.dijkstra(grid_int, indices=batch16), batch_reps)
    t_bp_1t = bench_median_ms(
        lambda: bpath_scipy.dijkstra(bg_int, indices=batch16, workers=1),
        batch_reps,
    )
    t_bp_mt = bench_median_ms(
        lambda: bpath_scipy.dijkstra(bg_int, indices=batch16, workers=args.workers),
        batch_reps,
    )
    record("Batch 16-source SSSP (1 thread)", t_sp, t_bp_1t, "C99 solve_batch 1T")
    record(
        f"Batch 16-source SSSP ({args.workers} threads)",
        t_sp,
        t_bp_mt,
        "C99 pthreads work-stealing",
    )

    # 8. Johnson negative-edge batch (32 sources on 20k m=100k graph with ~35% negative edges)
    j_src32 = np.linspace(0, 19_999, 32, dtype=np.int32)
    t_sp_j = bench_median_ms(lambda: csg.johnson(neg_20k, indices=j_src32), batch_reps)
    t_bp_j1 = bench_median_ms(
        lambda: bpath_scipy.johnson(neg_20k, indices=j_src32, workers=1), batch_reps
    )
    t_bp_jm = bench_median_ms(
        lambda: bpath_scipy.johnson(neg_20k, indices=j_src32, workers=args.workers), batch_reps
    )
    record("Johnson negative weights 32-src (20k, 1T)", t_sp_j, t_bp_j1, "~35% negative arcs")
    record(
        f"Johnson negative weights 32-src (20k, {args.workers}T)",
        t_sp_j,
        t_bp_jm,
        "Bellman-Ford + C99 radix16",
    )

    # 9. Sublinear geodesic k-NN CSR matrix (32 sources, k=16 on 500k grid)
    knn_src32 = np.linspace(0, 499_999, 32, dtype=np.int32)

    def _scipy_knn32():
        d = csg.dijkstra(grid_int, indices=knn_src32)
        return np.argpartition(d, 17, axis=1)[:, :17]

    t_sp_knn = bench_median_ms(_scipy_knn32, batch_reps)
    t_bp_knn = bench_median_ms(
        lambda: bpath_scipy.k_nearest_csr(bg_int, k=16, indices=knn_src32, workers=args.workers),
        args.reps * 2,
    )
    record(
        f"Geodesic k-NN CSR (k=16, 32 src, 500k, {args.workers}T)",
        t_sp_knn,
        t_bp_knn,
        "O(K*k) RAM vs dense",
    )

    # 10. Exact graph_diameter: streaming (method='exact') vs iFUB (method='ifub')
    t_sp_diam = bench_median_ms(lambda: float(np.max(csg.dijkstra(diam_2k))), batch_reps)
    t_bp_diam_stream = bench_median_ms(
        lambda: bpath_scipy.graph_diameter(
            diam_2k, method="exact", chunk_size=128, workers=args.workers
        ),
        args.reps,
    )
    t_bp_diam_ifub = bench_median_ms(
        lambda: bpath_scipy.graph_diameter(
            diam_2k, directed=False, method="ifub", workers=args.workers
        ),
        args.reps * 2,
    )
    record(
        f"Exact graph_diameter streaming (2.5k, {args.workers}T)",
        t_sp_diam,
        t_bp_diam_stream,
        "constant O(chunk*N) RAM",
    )
    record(
        f"Exact graph_diameter iFUB (2.5k, {args.workers}T)",
        t_sp_diam,
        t_bp_diam_ifub,
        "triangle-inequality fringe prune",
    )

    # 10b. Sublinear 16x16 OD cost matrix on 500k grid (BPATH_STOP_ALL_TARGETS vs SciPy 16-src)
    od_orig16 = np.linspace(10_000, 490_000, 16, dtype=np.int32)
    od_dest16 = np.minimum(od_orig16 + 25, 499_999)
    t_sp_od = bench_median_ms(
        lambda: csg.dijkstra(grid_int, indices=od_orig16)[:, od_dest16], batch_reps
    )
    t_bp_od = bench_median_ms(
        lambda: bpath_scipy.od_cost_matrix(bg_int, od_orig16, od_dest16, workers=args.workers),
        args.reps,
    )
    record(
        f"16x16 OD cost matrix (500k grid, {args.workers}T)",
        t_sp_od,
        t_bp_od,
        "BPATH_STOP_ALL_TARGETS",
    )

    # 11. Zero-preprocessing generational P2P & Bidirectional P2P (500k grid)
    _ = bg_int.bidirectional  # prebuild reverse CSR for amortized bi-P2P comparison
    t_sp = bench_median_ms(lambda: csg.dijkstra(grid_int, indices=250_250), args.reps)
    t_p2p = bench_median_ms(
        lambda: bpath_scipy.shortest_path_p2p(bg_int, 250_250, 250_300), args.reps * 3
    )
    t_bi = bench_median_ms(
        lambda: bpath_scipy.bidirectional_shortest_path(bg_int, 250_250, 250_300, workspace=ws),
        args.reps * 3,
    )
    record("Zero-preproc 50-hop P2P (500k grid)", t_sp, t_p2p, "Dial2 u32 generational")
    record("Bidirectional 50-hop P2P (500k grid)", t_sp, t_bi, "bidirectional generational")

    # 12. Goal-directed ALT(16) & Bi-ALT(16) full-diagonal P2P vs SciPy SSSP
    _, lm = bpath_scipy.alt_landmarks(bg_int, k=16, workspace=ws)
    t_sp = bench_median_ms(lambda: csg.dijkstra(grid_int, indices=0), args.reps)
    t_alt = bench_median_ms(
        lambda: bpath_scipy.alt_shortest_path(bg_int, lm, 0, 499_999, workspace=ws),
        args.reps * 3,
    )
    t_bialt = bench_median_ms(
        lambda: bpath_scipy.alt_shortest_path(
            bg_int, lm, 0, 499_999, bidirectional=True, workspace=ws
        ),
        args.reps * 3,
    )
    record("Full-diagonal P2P ALT(16) (500k grid)", t_sp, t_alt, "vs SciPy SSSP")
    record("Full-diagonal P2P Bi-ALT(16) (500k grid)", t_sp, t_bialt, "symmetric Bi-ALT")

    # 13. Half-RAM 8 B/arc float32 compact mode (direct from_compact + 16-src batch)
    bg_cmp = bpath_scipy.BPathCSGraph.from_compact(grid_f64)
    t_sp = bench_median_ms(lambda: csg.dijkstra(grid_f64, indices=0), args.reps)
    t_cmp = bench_median_ms(
        lambda: bpath_scipy.compact_dijkstra(bg_cmp, 0, workspace=cws), args.reps
    )
    record("Compact f32 8 B/arc SSSP (500k grid)", t_sp, t_cmp, "zero f64 CSR, -50% RAM")

    t_sp_c16 = bench_median_ms(lambda: csg.dijkstra(grid_f64, indices=batch16), batch_reps)
    t_cmp_16 = bench_median_ms(
        lambda: bpath_scipy.compact_dijkstra(bg_cmp, batch16, workers=args.workers), batch_reps
    )
    record(
        f"Compact f32 16-source batch (500k, {args.workers}T)",
        t_sp_c16,
        t_cmp_16,
        "8 B/arc multi-core",
    )

    # 14. Optional scikit-learn Isomap & sublinear LandmarkIsomap benchmark
    try:
        from sklearn.datasets import make_swiss_roll
        from sklearn.manifold import Isomap
    except ImportError:
        Isomap = None

    if Isomap is not None:
        x_roll, _ = make_swiss_roll(n_samples=2_000, random_state=42)
        t_sk_orig = bench_median_ms(
            lambda: Isomap(n_neighbors=10, n_components=2).fit_transform(x_roll), batch_reps
        )

        def _iso_bpath():
            with bpath_scipy.use_bpath(workers=args.workers):
                return Isomap(n_neighbors=10, n_components=2).fit_transform(x_roll)

        t_sk_bp = bench_median_ms(_iso_bpath, batch_reps)
        t_liso = bench_median_ms(
            lambda: bpath_scipy.LandmarkIsomap(
                n_neighbors=10, n_components=2, n_landmarks=48, workers=args.workers
            ).fit_transform(x_roll),
            args.reps,
        )
        record(
            f"scikit-learn Isomap (2k Swiss Roll, {args.workers}T)",
            t_sk_orig,
            t_sk_bp,
            "zero-config use_bpath()",
        )
        record(
            f"LandmarkIsomap(48) (2k Swiss Roll, {args.workers}T)",
            t_sk_orig,
            t_liso,
            "O(N*L) sublinear MDS",
        )

    payload = {
        "bpath_scipy_version": bpath_scipy.__version__,
        "detected_kernel": bpath_scipy.detected_kernel(),
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "workers": args.workers,
        "reps": args.reps,
        "benchmarks": rows_out,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
