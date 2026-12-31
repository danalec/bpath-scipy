<div align="center">

# `bpath-scipy`

[![CI](https://github.com/danalec/bpath-scipy/actions/workflows/ci.yml/badge.svg)](https://github.com/danalec/bpath-scipy/actions/workflows/ci.yml)
[![CodeQL](https://github.com/danalec/bpath-scipy/actions/workflows/codeql.yml/badge.svg)](https://github.com/danalec/bpath-scipy/actions/workflows/codeql.yml)
[![License: AGPL-3.0 + Commercial](https://img.shields.io/badge/License-AGPL--3.0%20%2B%20Commercial-blue.svg)](LICENSE)
[![GitHub Stars](https://img.shields.io/github/stars/danalec/bpath-scipy?style=flat&color=yellow)](https://github.com/danalec/bpath-scipy/stargazers)

**[Benchmarks](#benchmarks-vs-scipy-1181)** &nbsp;·&nbsp; **[Quick Start](#quick-start)** &nbsp;·&nbsp; **[Upstream SciPy Evaluation](docs/SCIPY_UPSTREAM_EVALUATION.md)** &nbsp;·&nbsp; **[Core Engine (`bpath`)](https://github.com/danalec/bpath)** &nbsp;·&nbsp; **[Security](SECURITY.md)**

<p>
  <sub>Drop-in <code>scipy.sparse.csgraph</code>, <code>scikit-learn</code> manifold &amp; Semi-Discrete OT backend • Native C99 work-stealing • Runtime <code>AVX-512VL</code> / <code>AVX2</code> / <code>SSE2</code> / <code>NEON</code> • PEP 561 <code>py.typed</code> • AGPL-3.0 + Commercial</sub>
</p>

</div>

---

**`bpath-scipy`** (`v0.3.0`) is a drop-in accelerated backend for `scipy.sparse.csgraph.{dijkstra, shortest_path, johnson, bellman_ford, floyd_warshall}`, `scikit-learn` manifold pipelines, whole-graph centrality, and Semi-Discrete Optimal Transport built on [`bpath-py`](https://github.com/danalec/bpath-py) / [`bpath`](https://github.com/danalec/bpath) — replacing SciPy's pointer-chasing 2012 Cython Fibonacci heap with non-comparison bit-parallel queues (`dial2` + IEEE-754 `radix16`) and pooled C99 worker threads.

- **Complete `scipy.sparse.csgraph` shortest-path parity (`dijkstra`, `shortest_path`, `johnson`, `bellman_ford`, `floyd_warshall`):** dense, masked, CSR/CSC/COO inputs, explicit `0.0` edges, duplicate summation, asymmetric & symmetric `directed=False` (**4.09×**), `unweighted=True`, inclusive `limit`, `min_only=True` 3-tuple `(dist, pred, sources)` with `int32` `-9999` sentinels, reachable-component `bellman_ford` parity, and active-frontier SPFA + C99 `radix16` `johnson` (**489.7×** on negative-weight graphs, with early Tarjan parent-cycle detection raising `NegativeCycleError`).
- **Sublinear sparse, iFUB diameter, parallel Brandes, `LandmarkIsomap` & Semi-Discrete OT (`v0.3`):** `O(N * k)` geodesic `k_nearest_csr` (**7 869.4×**), early-stopped `od_cost_matrix` (**5.58×**), triangle-inequality fringe-pruned exact `graph_diameter` (`method="ifub"`, **190.6×**), deterministic parallel Brandes `betweenness_centrality` & `harmonic_centrality`, zero-config `scikit-learn` `Isomap` patching (**5.74×**) + sublinear `O(N * L)` `LandmarkIsomap` (**24.6×**), linear-time Geodesic Laguerre Power Diagrams & Kantorovich Semi-Discrete Optimal Transport (`semidiscrete_ot_potentials`), `A*` / bidirectional (**2 050×**) / `ALT` / `Bi-ALT` (**472×**), periodic FIFO time-dependent & turn-restricted routing, and zero-`float64`-copy `8 B/arc` `float32` `BPathCSGraph.from_compact` (**19.7×** on 8T batches at `-50%` CSR RAM).
- **Why standalone instead of a core SciPy PR?** See [`docs/SCIPY_UPSTREAM_EVALUATION.md`](docs/SCIPY_UPSTREAM_EVALUATION.md) (BSD-3 vs. AGPL-3.0-only licensing and lack of a `csgraph` backend dispatcher).

---

## Benchmarks vs. SciPy `1.18.1`

Bare-metal CachyOS (`AMD Ryzen 7 255`, 16 MiB L3, `AVX-512VL`, `clang`, Python `3.14.10`, NumPy `2.5.5`, SciPy `1.18.1`, scikit-learn `1.10.0`, median of 5 runs; [`results/bpath_scipy_bench.json`](results/bpath_scipy_bench.json)):

| Workload | SciPy `1.18.1` (ms) | `bpath-scipy` (ms) | **Speedup** | Notes |
|---|---:|---:|---:|---|
| SSSP `500k` int grid (`BPathCSGraph`) | 77.219 | **16.982** | **4.55×** | Zero-copy amortized |
| SSSP `500k` `float64` grid (`BPathCSGraph`) | 71.526 | **46.143** | **1.55×** | `radix16` / `dial2` |
| SSSP `200k` random `m=1M` `float64` | 62.200 | **23.484** | **2.65×** | `BPathCSGraph` |
| Undirected symmetric SSSP (`500k` grid) | 127.145 | **31.059** | **4.09×** | Symmetric fast path |
| Voronoi `min_only=True`, 64 seeds (`500k`) | 115.348 | **30.444** | **3.79×** | 3-tuple `dist+pred+src` |
| Isochrone `limit=400`, `sparse_dijkstra` (`500k`) | 0.819 | **0.041** | **19.98×** | Returns `csr_array` |
| Batch 16-source SSSP (`workers=8`) | 1 377.881 | **100.287** | **13.74×** | C99 `pthreads` work-stealing |
| Johnson negative weights, 32-src (`20k`, `1T`) | 5 915.409 | **39.358** | **150.30×** | `~35%` negative arcs |
| Johnson negative weights, 32-src (`20k`, `8T`) | 5 915.409 | **12.081** | **489.66×** | SPFA + C99 `radix16` |
| Geodesic `k_nearest_csr` (`k=16`, 32 src, `500k`, `8T`) | 3 182.944 | **0.404** | **7 869.43×** | `O(K * k)` RAM vs. dense |
| Exact `graph_diameter` streaming (`2.5k`, `8T`) | 598.655 | **29.490** | **20.30×** | Constant `O(chunk * N)` RAM |
| Exact `graph_diameter` iFUB (`2.5k`, `8T`) | 598.655 | **3.141** | **190.61×** | Triangle-inequality fringe prune |
| `16×16` `od_cost_matrix` (`500k` grid, `8T`) | 1 241.114 | **222.591** | **5.58×** | `BPATH_STOP_ALL_TARGETS` |
| Zero-preproc 50-hop P2P (`500k` grid) | 88.934 | **0.083** | **1 070.51×** | `shortest_path_p2p` |
| Bidirectional 50-hop P2P (`500k` grid) | 88.934 | **0.043** | **2 049.59×** | `bidirectional_shortest_path` |
| Full-diagonal P2P `Bi-ALT(16)` (`500k` grid) | 75.494 | **0.160** | **472.01×** | Symmetric `Bi-ALT` |
| Compact `f32` `8 B/arc` SSSP (`500k` grid) | 72.917 | **30.398** | **2.40×** | Zero `f64` CSR, `-50%` RAM |
| Compact `f32` 16-source batch (`500k`, `8T`) | 1 291.969 | **65.461** | **19.74×** | `8 B/arc` multi-core |
| `scikit-learn` `Isomap` (`2k` Swiss Roll, `8T`) | 815.670 | **142.214** | **5.74×** | Zero-config `use_bpath()` |
| `LandmarkIsomap(48)` (`2k` Swiss Roll, `8T`) | 815.670 | **33.192** | **24.57×** | `O(N * L)` sublinear MDS |

> **Scope note:** SciPy `csgraph` does not provide native geodesic $k$-NN or single-pair P2P APIs; `k_nearest_csr` (**7 869.4×**) compares early-stop sparse CSR output against SciPy dense SSSP + `np.argpartition`, and P2P / `ALT` (**374×–2 050×**) compare a point-to-point query against full single-source SciPy SSSP.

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

# 1. Full csgraph parity: Dijkstra, Johnson, Bellman-Ford & Floyd-Warshall (C99 multi-core)
dist, pred = bpath_scipy.dijkstra(G, indices=[0, 42, 99], return_predecessors=True, workers=-1)
dist_neg = bpath_scipy.johnson(G_signed, indices=[0, 42], workers=-1)
dist_bf = bpath_scipy.bellman_ford(G_signed, indices=0)

# 2. Zero-code-change context manager (patches csgraph + scikit-learn Isomap)
with bpath_scipy.use_bpath(workers=-1, cache=True):
    emb = Isomap(n_neighbors=10, n_components=2).fit_transform(X)

# 3. Sublinear O(N * L) LandmarkIsomap for 100k-500k point manifolds
emb_fast = bpath_scipy.LandmarkIsomap(n_neighbors=12, n_landmarks=64, workers=-1).fit_transform(X)
```

<details>
<summary><strong>Geodesic <code>k_nearest_csr</code>, iFUB diameter, Brandes centrality, Semi-Discrete OT, <code>ALT</code>, FIFO/turns &amp; direct <code>8 B/arc</code> compact <code>f32</code></strong></summary>

```python
bg = bpath_scipy.BPathCSGraph(G)

# Sublinear O(N * k) geodesic k-NN CSR, radius isochrones & Origin-Destination matrices
knn_csr = bpath_scipy.k_nearest_csr(bg, k=16, workers=-1)
iso_csr = bpath_scipy.sparse_dijkstra(bg, indices=[0, 42], limit=150.0, workers=-1)
od_mat = bpath_scipy.od_cost_matrix(bg, origins=[0, 10], destinations=[100, 200], workers=-1)

# Exact iFUB diameter (190x faster) & deterministic parallel Brandes / harmonic centrality
diam = bpath_scipy.graph_diameter(bg, directed=False, method="ifub", workers=-1)
bc = bpath_scipy.betweenness_centrality(bg, workers=-1)
hc = bpath_scipy.harmonic_centrality(bg, normalized=True, workers=-1)

# Geodesic Laguerre Power Diagrams & Semi-Discrete Optimal Transport (signed potentials)
pd = bpath_scipy.geodesic_power_diagram(G, sites=[0, 50, 100], weights=[1.5, 0.0, -0.8])
ot = bpath_scipy.semidiscrete_ot_potentials(G, mu, target_sites=[0, 50, 100], target_mass=nu)

# Direct zero-f64-copy 8 B/arc float32 compact mode (single-source & multi-core batches)
bg_f32 = bpath_scipy.BPathCSGraph.from_compact(G_f32)
dist_f32 = bpath_scipy.compact_dijkstra(bg_f32, indices=[0, 42, 99], workers=-1)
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

Dual-licensed under **GNU AGPL-3.0-only** ([`LICENSE`](LICENSE)) for open-source use, or a **commercial license** ([`LICENSE-COMMERCIAL.md`](LICENSE-COMMERCIAL.md)) for closed-source / proprietary / SaaS deployments (contact `danalec@gmail.com`).

## Star History

<a href="https://star-history.com/#danalec/bpath-scipy&Date">
<picture>
<source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=danalec/bpath-scipy&type=Date&theme=dark">
<source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=danalec/bpath-scipy&type=Date">
<img alt="Star History Chart" src="https://api.star-history.com/svg?repos=danalec/bpath-scipy&type=Date">
</picture>
</a>
