<div align="center">

# `bpath-scipy`

[![CI](https://github.com/danalec/bpath-scipy/actions/workflows/ci.yml/badge.svg)](https://github.com/danalec/bpath-scipy/actions/workflows/ci.yml)
[![CodeQL](https://github.com/danalec/bpath-scipy/actions/workflows/codeql.yml/badge.svg)](https://github.com/danalec/bpath-scipy/actions/workflows/codeql.yml)
[![License: AGPL-3.0 + Commercial](https://img.shields.io/badge/License-AGPL--3.0%20%2B%20Commercial-blue.svg)](LICENSE)
[![GitHub Stars](https://img.shields.io/github/stars/danalec/bpath-scipy?style=flat&color=yellow)](https://github.com/danalec/bpath-scipy/stargazers)

**[Benchmarks](#benchmarks-vs-scipy-1181)** &nbsp;·&nbsp; **[Quick Start](#quick-start)** &nbsp;·&nbsp; **[Upstream SciPy Evaluation](docs/SCIPY_UPSTREAM_EVALUATION.md)** &nbsp;·&nbsp; **[Core Engine (`bpath`)](https://github.com/danalec/bpath)** &nbsp;·&nbsp; **[Security](SECURITY.md)**

<p>
  <sub>Drop-in <code>scipy.sparse.csgraph</code> &amp; <code>scikit-learn</code> backend • Native C99 work-stealing • Runtime <code>AVX-512VL</code> / <code>AVX2</code> / <code>SSE2</code> / <code>NEON</code> • AGPL-3.0 + Commercial</sub>
</p>

</div>

---

**`bpath-scipy`** is a drop-in accelerated backend for `scipy.sparse.csgraph.{dijkstra, shortest_path, johnson}` and `scikit-learn` manifold pipelines built on [`bpath-py`](https://github.com/danalec/bpath-py) / [`bpath`](https://github.com/danalec/bpath) — replacing SciPy's pointer-chasing 2012 Cython Fibonacci heap with non-comparison bit-parallel queues (`dial2` + IEEE-754 `radix16`) and pooled C99 worker threads.

- **100% SciPy parity + negative weights (`johnson`):** dense, masked, CSR/CSC/COO inputs, explicit `0.0` edges, duplicate summation, asymmetric & symmetric `directed=False` (**4.13×**), `unweighted=True`, inclusive `limit`, `min_only=True` 3-tuple `(dist, pred, sources)` with `int32` `-9999` sentinels, and active-frontier Bellman–Ford + C99 `radix16` `johnson` (**356.6×** on negative-weight graphs, raising `NegativeCycleError` on negative cycles).
- **Sublinear sparse, streaming & `v0.2` routing:** native C99 `pthreads`/Win32 work-stealing batch (**33.2×** on 8T), `O(N * k)` geodesic `k_nearest_csr` (**7 508.7×**), constant-RAM streaming `dijkstra_chunks` / `graph_diameter` (**23.0×**) / `closeness_centrality`, zero-config `scikit-learn` `Isomap` patching (**4.02×**), `A*` / bidirectional (**2 389×**) / `ALT` (**837×**), periodic FIFO time-dependent & turn-restricted routing (with P-loops), and half-RAM `8 B/arc` `float32` compact mode.
- **Why standalone instead of a core SciPy PR?** See [`docs/SCIPY_UPSTREAM_EVALUATION.md`](docs/SCIPY_UPSTREAM_EVALUATION.md) (BSD-3 vs. AGPL-3.0-only licensing and lack of a `csgraph` backend dispatcher).

---

## Benchmarks vs. SciPy `1.18.1`

Bare-metal CachyOS (`AMD Ryzen 7 255`, 16 MiB L3, `AVX-512VL`, `clang`, Python `3.14.10`, NumPy `2.5.5`, SciPy `1.18.1`, median of 5 runs; [`results/bpath_scipy_bench.json`](results/bpath_scipy_bench.json)):

| Workload | SciPy `1.18.1` (ms) | `bpath-scipy` (ms) | **Speedup** | Notes |
|---|---:|---:|---:|---|
| SSSP `500k` int grid (one-shot CSR) | 103.163 | **33.070** | **3.12×** | Includes CSR ingest |
| SSSP `500k` int grid (`BPathCSGraph`) | 103.163 | **24.246** | **4.25×** | Amortized CSR |
| SSSP `500k` `float64` grid (`BPathCSGraph`) | 94.656 | **59.523** | **1.59×** | `radix16` / `dial2` |
| SSSP `200k` random `m=1M` `float64` | 104.289 | **29.311** | **3.56×** | `BPathCSGraph` |
| Undirected symmetric SSSP (`500k` grid) | 169.024 | **40.953** | **4.13×** | Symmetric fast path |
| Voronoi `min_only=True`, 64 seeds (`500k`) | 163.265 | **36.081** | **4.52×** | 3-tuple `dist+pred+src` |
| Isochrone `limit=400`, dense return (`500k`) | 0.913 | **0.099** | **9.22×** | Exact `ndarray` |
| Isochrone `limit=400`, `sparse_dijkstra` (`500k`) | 0.913 | **0.044** | **20.56×** | Returns `csr_array` |
| Batch 16-source SSSP (`workers=1`) | 1 903.818 | **307.500** | **6.19×** | C99 `solve_batch` 1T |
| Batch 16-source SSSP (`workers=8`) | 1 903.818 | **57.335** | **33.20×** | C99 `pthreads` work-stealing |
| Johnson negative weights, 32-src (`20k`, `1T`) | 4 365.879 | **36.131** | **120.83×** | `~35%` negative arcs |
| Johnson negative weights, 32-src (`20k`, `8T`) | 4 365.879 | **12.244** | **356.58×** | Bellman–Ford + C99 `radix16` |
| Geodesic `k_nearest_csr` (`k=16`, 32 src, `500k`, `8T`) | 3 031.888 | **0.404** | **7 508.69×** | `O(K * k)` RAM vs. dense |
| Exact `graph_diameter` (`2.5k` grid, `8T`) | 805.441 | **35.013** | **23.00×** | Constant `O(chunk * N)` RAM |
| Zero-preproc 50-hop P2P (`500k` grid) | 119.103 | **0.140** | **852.49×** | `shortest_path_p2p` |
| Bidirectional 50-hop P2P (`500k` grid) | 119.103 | **0.050** | **2 389.09×** | `bidirectional_shortest_path` |
| Full-diagonal P2P `ALT(16)` (`500k` grid) | 105.583 | **0.126** | **837.25×** | vs. SciPy SSSP |
| Full-diagonal P2P `Bi-ALT(16)` (`500k` grid) | 105.583 | **0.191** | **553.87×** | Symmetric `Bi-ALT` |
| Compact `f32` `8 B/arc` SSSP (`500k` grid) | 95.698 | **41.586** | **2.30×** | `-47%` CSR RAM |
| `scikit-learn` `Isomap` (`2k` Swiss Roll, `8T`) | 863.248 | **214.719** | **4.02×** | Zero-config `use_bpath()` |

> **Scope note:** SciPy `csgraph` does not provide native geodesic $k$-NN or single-pair P2P APIs; `k_nearest_csr` (**7 508.7×**) compares early-stop sparse CSR output against SciPy dense SSSP + `np.argpartition`, and P2P / `ALT` (**554×–2 389×**) compare a point-to-point query against full single-source SciPy SSSP.

---

## Quick Start

Install from GitHub *(PyPI package not yet published)*:

```bash
git clone --depth 1 --recurse-submodules https://github.com/danalec/bpath-py.git
pip install numpy scipy
pip install --no-build-isolation ./bpath-py
pip install --no-deps "git+https://github.com/danalec/bpath-scipy.git"
```

```python
from sklearn.manifold import Isomap
import bpath_scipy

# 1. Drop-in Dijkstra & Johnson (supports negative edge weights + C99 multi-threading)
dist, pred = bpath_scipy.dijkstra(G, indices=[0, 42, 99], return_predecessors=True, workers=-1)
dist_neg = bpath_scipy.johnson(G_signed, indices=[0, 42], workers=-1)

# 2. Zero-code-change context manager (patches SciPy csgraph + scikit-learn Isomap)
with bpath_scipy.use_bpath(workers=-1, cache=True):
    emb = Isomap(n_neighbors=10, n_components=2).fit_transform(X)
```

<details>
<summary><strong>Geodesic <code>k_nearest_csr</code>, streaming <code>dijkstra_chunks</code> / metrics, <code>A*</code>/<code>ALT</code>, FIFO/turns &amp; compact <code>f32</code></strong></summary>

```python
bg = bpath_scipy.BPathCSGraph(G)

# Sublinear O(N * k) geodesic k-NN CSR matrix & radius isochrones (no dense N^2 allocation)
knn_csr = bpath_scipy.k_nearest_csr(bg, k=16, workers=-1)
iso_csr = bpath_scipy.sparse_dijkstra(bg, indices=[0, 42], limit=150.0, workers=-1)

# Constant-RAM streaming chunks & exact whole-graph metrics
for sub_idx, d_chunk in bpath_scipy.dijkstra_chunks(bg, chunk_size=256, workers=-1, copy_chunks=False):
    pass
diam = bpath_scipy.graph_diameter(bg, chunk_size=256, workers=-1)
cc = bpath_scipy.closeness_centrality(bg, chunk_size=256, workers=-1)

# Goal-directed P2P (zero-preproc, bidirectional, A*, and ALT / Bi-ALT landmarks)
length, path = bpath_scipy.bidirectional_shortest_path(bg, start=250_250, goal=250_300)
bg, lm = bpath_scipy.alt_landmarks(bg, k=16)
length, path = bpath_scipy.alt_shortest_path(bg, lm, start=0, goal=499_999, bidirectional=True)

# Road-network routing: periodic FIFO travel times & intersection turn restrictions (P-loops)
rush = bpath_scipy.PiecewiseLinearProfile([(0.0, 2.0), (8.0, 6.0), (20.0, 2.0)], period=24.0)
arrival, path = bpath_scipy.time_dependent_shortest_path(G_road, 0, 4, departure_time=8.0, travel_time=rush)
cost, path = bpath_scipy.turn_restricted_shortest_path(G_road, [(0, 1, 4, float("inf"))], 0, 4)

# Half-RAM 8 B/arc float32 compact mode (SSSP, sparse isochrones, Voronoi, P2P)
dist_f32 = bpath_scipy.compact_dijkstra(bg, index=0)
```

</details>

---

## Related `bpath` Projects

- [`danalec/bpath`](https://github.com/danalec/bpath) — Core C99 shortest-path engine &amp; 34 Lean 4 theorems
- [`danalec/bpath-py`](https://github.com/danalec/bpath-py) — Zero-dependency CPython C99 bindings
- [`danalec/bpath-nx`](https://github.com/danalec/bpath-nx) — Drop-in NetworkX 3.x backend (`backend="bpath"`)
- [`danalec/bpath-pg`](https://github.com/danalec/bpath-pg) — PostgreSQL shortest-path, isochrone &amp; Voronoi extension
- [`danalec/bpath-bio`](https://github.com/danalec/bpath-bio) — Computational biology &amp; parallel Brandes centrality engine
- [`danalec/bpath-isis`](https://github.com/danalec/bpath-isis) — Service-provider IS-IS ECMP, Flex-Algo &amp; TI-LFA engine
- [`danalec/bpath-rs`](https://github.com/danalec/bpath-rs) — `#![no_std]` Rust crates (`bpath` &amp; `bpath-simd`)

## License

Dual-licensed under **GNU AGPL-3.0-only** ([`LICENSE`](LICENSE)) for open-source use, or a **commercial license** for closed-source / proprietary / SaaS deployments (contact `danalec@gmail.com`).

## Star History

<a href="https://star-history.com/#danalec/bpath-scipy&Date">
<picture>
<source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=danalec/bpath-scipy&type=Date&theme=dark">
<source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=danalec/bpath-scipy&type=Date">
<img alt="Star History Chart" src="https://api.star-history.com/svg?repos=danalec/bpath-scipy&type=Date">
</picture>
</a>
