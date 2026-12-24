# Technical Evaluation: Upstream SciPy Patch vs. Standalone `bpath-scipy`

This note evaluates two integration paths for accelerating `scipy.sparse.csgraph.dijkstra` with `bpath`:

1. **Patching `scipy/scipy` upstream** (modifying `scipy/sparse/csgraph/_shortest_path.pyx` or adding a backend hook).
2. **Shipping `bpath-scipy` as a standalone drop-in package** built on top of [`bpath-py`](https://github.com/danalec/bpath-py).

---

## 1. Why `scipy.sparse.csgraph.dijkstra` Leaves Performance on the Table

SciPy's `_shortest_path.pyx` (written in Cython in 2012) has four structural bottlenecks on modern CPUs:

1. **Pointer-chasing Fibonacci heap:** Every node maintains 4 heap pointers (`parent`, `left_sibling`, `right_sibling`, `children`) plus rank/state fields inside a single `FibonacciNode` struct. On 200k–2M-node graphs, every `extract_min` and `decrease_key` triggers L3 cache misses chasing heap links instead of bit-parallel bucket scans (`ctz`) or contiguous radix buckets.
2. **Single-threaded Cython loop for multi-source `indices`:** `dijkstra(G, indices=batch)` executes sources strictly sequentially inside one thread (even though the graph CSR is read-only and each source is embarrassingly parallel).
3. **$\Theta(n)$ dense allocation & initialization even under tight `limit`:** Calling `dijkstra(G, indices=s, limit=15.0)` allocates and fills an $O(n)$ distance array and visits initialization loops even when only 50 nodes lie within radius `15.0`.
4. **No goal-directed P2P (`ALT`/`Bi-ALT`), signed seed potentials ($d_0 \in \mathbb{R}$), or `8 B/arc` `float32` compact mode.**

---

## 2. Feasibility of an Upstream `scipy/scipy` Patch

| Factor | Upstream PR to `scipy/scipy` | Standalone `bpath-scipy` |
|---|---|---|
| **License compatibility** | **Blocker for vendoring `bpath` directly:** SciPy is strictly **BSD-3-Clause**; `bpath` is **AGPL-3.0-only** (copyleft cannot be vendored into BSD-3 without a commercial license). | **Zero friction:** AGPL-3.0-only end-to-end across `bpath`, `bpath-py`, and `bpath-scipy` (commercial license available). |
| **Plugin / backend dispatcher** | `scipy.sparse.csgraph` has **no** pluggable backend registry (unlike NetworkX 3.x `backend="bpath"`). Adding a new `csgraph` dispatch protocol requires a SciPy mailing-list RFC / SPEC and multi-release deprecation review. | Available **immediately** via `from bpath_scipy import dijkstra, shortest_path, use_bpath`. |
| **SIMD & runtime dispatch** | SciPy avoids target-specific inline AVX-512VL / `CPUID`+`XGETBV` C99 kernels inside `csgraph` Cython files. | Full runtime `AVX-512VL` / `AVX2` / `SSE2` / `NEON` / `SWAR` dispatch inherited from `bpath-py v0.2`. |
| **Non-SSSP extensions** | Adding `sparse_dijkstra` (CSR return), signed potentials, `ALT` landmarks, and `float32` compact CSR would expand SciPy's public API surface (long review cycle). | Ships all four extensions alongside 100%-compatible `dijkstra` / `shortest_path`. |

---

## 3. Recommended Strategy

1. **Ship `bpath-scipy` now** for immediate production use (`pip install bpath-scipy` / `with bpath_scipy.use_bpath(): ...`), keeping 100% behavioral parity with `scipy.sparse.csgraph.dijkstra` (including explicit `0.0` edges, asymmetric `directed=False`, `min_only=True` 3-tuple `(dist, pred, sources)`, `-9999` `int32` sentinels, and automatic SciPy fallback for negative weights or `'BF'`/`'J'`/`'FW'`).
2. **Optional future upstream SciPy RFC (two clean-room BSD-3 tracks):**
   - **Track A (Algorithmic upgrade inside SciPy):** Replace the 2012 Cython `FibonacciHeap` in `scipy/sparse/csgraph/_shortest_path.pyx` with a clean-room BSD-3 4-ary indexed heap + IEEE-754 Base-16 Radix Heap (eliminating pointer chasing with ~200 lines of C++/Cython and zero new dependencies).
   - **Track B (Ecosystem dispatcher):** Propose a lightweight `scipy.sparse.csgraph` backend hook (mirroring `scipy.fft.set_backend` / NetworkX's `backend=` entry point) so external engines (`bpath-scipy`, `cupyx.scipy.sparse.csgraph`, `graphblas`) can register natively without monkey-patching.
