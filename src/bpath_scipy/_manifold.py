"""Sublinear geodesic Farthest-Point Sampling and O(N * L) Landmark Isomap."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from ._convert import BPathCSGraph, _compile_graph
from ._solver import _get_ws, _solve_batch_dense, dijkstra


def farthest_point_sampling(
    csgraph,
    k: int,
    *,
    start: int = 0,
    directed: bool = False,
    unweighted: bool = False,
    cache: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact geodesic Farthest-Point Sampling (FPS) selecting ``k`` peripheral landmarks.

    Maintains the running Voronoi distance envelope ``min_{s in S} d(s, v)`` incrementally
    in ``k`` single-source ``bpath`` passes without ever allocating an ``(N, N)`` matrix.

    Returns ``(landmarks, min_distances)`` where ``landmarks`` has shape ``(min(k, N),)``
    and ``min_distances`` has shape ``(N,)``.
    """
    k_int = int(k)
    if k_int < 0:
        raise ValueError("k must be >= 0")

    compiled = _compile_graph(csgraph, directed=directed, unweighted=unweighted, use_cache=cache)
    if compiled.has_negative:
        raise ValueError("farthest_point_sampling requires non-negative edge weights")

    n = compiled.num_nodes
    if n == 0 or k_int == 0:
        return np.empty(0, dtype=np.int32), np.full(n, np.inf, dtype=np.float64)

    s0 = int(start)
    if s0 < 0:
        s0 += n
    if s0 < 0 or s0 >= n:
        raise ValueError(f"start index {start} out of bounds for graph of size {n}")

    assert compiled.graph is not None
    graph = compiled.graph
    ws = _get_ws(None)
    m = min(k_int, n)
    selected = np.empty(m, dtype=np.int32)
    chosen_mask = np.zeros(n, dtype=bool)
    min_dist = np.full(n, np.inf, dtype=np.float64)
    d_buf = np.empty(n, dtype=np.float64)

    cur = s0
    for i in range(m):
        selected[i] = cur
        chosen_mask[cur] = True
        graph.solve([cur], d_out=d_buf, workspace=ws, as_numpy=True)
        np.minimum(min_dist, d_buf, out=min_dist)
        if i + 1 < m:
            # Prefer farthest reachable unchosen vertex; fall back to unreachable component if any.
            unreach = (~chosen_mask) & (~np.isfinite(min_dist))
            if bool(np.any(unreach)):
                cur = int(np.flatnonzero(unreach)[0])
            else:
                cand_d = np.where(chosen_mask, -1.0, min_dist)
                cur = int(np.argmax(cand_d))

    return selected, min_dist


class LandmarkIsomap:
    """Sublinear ``O(N * L)`` Landmark Isomap (De Silva & Tenenbaum, 2002) powered by ``bpath``.

    Replaces ``scikit-learn``'s ``O(N^2)`` dense geodesic matrix and ``O(N^3)`` MDS
    eigendecomposition with ``L`` multi-threaded ``bpath`` geodesic solves + ``O(L^3 + L^2 N)``
    Nyström landmark triangulation, scaling manifold embedding from ``2k`` to ``500k+`` points.
    """

    def __init__(
        self,
        n_neighbors: int = 10,
        n_components: int = 2,
        n_landmarks: int = 64,
        *,
        landmark_strategy: str = "fps",
        workers: int = -1,
        random_state: int | None = 42,
    ) -> None:
        if n_neighbors < 1:
            raise ValueError("n_neighbors must be >= 1")
        if n_components < 1:
            raise ValueError("n_components must be >= 1")
        if n_landmarks < n_components + 1:
            raise ValueError("n_landmarks must be >= n_components + 1")
        if landmark_strategy not in ("fps", "random", "uniform"):
            raise ValueError("landmark_strategy must be 'fps', 'random', or 'uniform'")

        self.n_neighbors = int(n_neighbors)
        self.n_components = int(n_components)
        self.n_landmarks = int(n_landmarks)
        self.landmark_strategy = landmark_strategy
        self.workers = int(workers)
        self.random_state = random_state

        self.embedding_: np.ndarray | None = None
        self.landmarks_: np.ndarray | None = None
        self.landmark_geodesics_: np.ndarray | None = None
        self._kdtree: cKDTree | None = None
        self._mean_sq_landmarks: np.ndarray | None = None
        self._proj_pinv: np.ndarray | None = None

    @staticmethod
    def _build_knn_csr(x: np.ndarray, k: int) -> tuple[cKDTree, sp.csr_array]:
        n = int(x.shape[0])
        k_eff = min(k, max(1, n - 1))
        tree = cKDTree(x)
        dists, nbrs = tree.query(x, k=k_eff + 1, workers=-1)
        # Drop self (column 0) and build symmetric undirected Euclidean k-NN CSR.
        d_sub = np.asarray(dists[:, 1:], dtype=np.float64)
        j_sub = np.asarray(nbrs[:, 1:], dtype=np.int32)
        rows = np.repeat(np.arange(n, dtype=np.int32), k_eff)
        cols = j_sub.ravel()
        vals = np.maximum(d_sub.ravel(), 1e-15)

        u_all = np.concatenate([rows, cols])
        v_all = np.concatenate([cols, rows])
        w_all = np.concatenate([vals, vals])
        order = np.lexsort((w_all, v_all, u_all))
        u_s, v_s, w_s = u_all[order], v_all[order], w_all[order]
        first = np.empty(u_s.size, dtype=bool)
        first[0] = True
        first[1:] = (u_s[1:] != u_s[:-1]) | (v_s[1:] != v_s[:-1])
        csr = sp.csr_array((w_s[first], (u_s[first], v_s[first])), shape=(n, n), dtype=np.float64)
        return tree, csr

    def fit_from_graph(self, csgraph) -> LandmarkIsomap:
        """Fit ``LandmarkIsomap`` directly from a precomputed sparse proximity graph."""
        bg = (
            csgraph
            if isinstance(csgraph, BPathCSGraph) and not csgraph.directed
            else BPathCSGraph(csgraph, directed=False)
        )
        n = bg.num_nodes
        l_eff = min(self.n_landmarks, n)
        if l_eff < self.n_components:
            raise ValueError(f"Graph size ({n}) must be >= n_components ({self.n_components})")

        rng = np.random.default_rng(self.random_state)
        if self.landmark_strategy == "fps":
            start = int(rng.integers(0, n))
            lm_idx, _ = farthest_point_sampling(bg, l_eff, start=start, directed=False)
        elif self.landmark_strategy == "random":
            lm_idx = np.sort(rng.choice(n, size=l_eff, replace=False)).astype(np.int32)
        else:
            lm_idx = np.linspace(0, n - 1, l_eff, dtype=np.int32)

        # Solve L x N geodesic matrix across C99 worker threads in O(L * N) RAM.
        d_ln = np.empty((l_eff, n), dtype=np.float64)
        _solve_batch_dense(
            bg.raw,
            lm_idx.astype(np.uint32),
            limit_f=float("inf"),
            return_predecessors=False,
            workers=self.workers,
            executor="auto",
            kernel="auto",
            workspace=None,
            d_out=d_ln,
            pr_out_u32=None,
        )

        # Replace any disconnected pairs with 2x max finite geodesic distance so MDS remains finite.
        if not bool(np.all(np.isfinite(d_ln))):
            finite_vals = d_ln[np.isfinite(d_ln)]
            cap = float(2.0 * np.max(finite_vals)) if finite_vals.size > 0 else 1.0
            d_ln = np.where(np.isfinite(d_ln), d_ln, cap)

        sq_ln = d_ln * d_ln
        sq_ll = sq_ln[:, lm_idx]
        # Double-center the L x L landmark squared-distance submatrix: B_L = -0.5 * H * D_L^2 * H.
        row_mean = np.mean(sq_ll, axis=1, keepdims=True)
        col_mean = np.mean(sq_ll, axis=0, keepdims=True)
        grand_mean = float(np.mean(sq_ll))
        b_ll = -0.5 * (sq_ll - row_mean - col_mean + grand_mean)
        b_ll = 0.5 * (b_ll + b_ll.T)

        eigvals, eigvecs = np.linalg.eigh(b_ll)
        order = np.argsort(eigvals)[::-1][: self.n_components]
        pos_vals = np.maximum(eigvals[order], 1e-12)
        vecs = eigvecs[:, order]

        # De Silva & Tenenbaum pseudoinverse triangulation operator L^# = V * Lambda^{-1/2}.
        proj_pinv = vecs / np.sqrt(pos_vals)[None, :]
        mean_sq_lm = np.mean(sq_ll, axis=1)  # shape (L,)

        # Embed all N vertices in O(N * L * d) via -0.5 * L^#^T * (delta_x - delta_mu).
        centered = -0.5 * (sq_ln - mean_sq_lm[:, None])  # shape (L, N)
        self.embedding_ = (centered.T @ proj_pinv).astype(np.float64, copy=False)
        self.landmarks_ = lm_idx
        self.landmark_geodesics_ = d_ln
        self._mean_sq_landmarks = mean_sq_lm
        self._proj_pinv = proj_pinv
        return self

    def fit(self, x: np.ndarray, y=None) -> LandmarkIsomap:
        """Build symmetric Euclidean ``k``-NN graph from ``x`` and fit ``LandmarkIsomap``."""
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D feature array, got shape {arr.shape}")
        tree, knn_csr = self._build_knn_csr(arr, self.n_neighbors)
        self._kdtree = tree
        return self.fit_from_graph(knn_csr)

    def fit_transform(self, x: np.ndarray, y=None) -> np.ndarray:
        """Fit ``LandmarkIsomap`` on ``x`` and return the ``(N, n_components)`` embedding."""
        self.fit(x, y=y)
        assert self.embedding_ is not None
        return self.embedding_

    def transform(self, x_new: np.ndarray) -> np.ndarray:
        """Out-of-sample Nyström triangulation for new points ``x_new``."""
        if (
            self._kdtree is None
            or self.landmark_geodesics_ is None
            or self._mean_sq_landmarks is None
            or self._proj_pinv is None
        ):
            raise RuntimeError("LandmarkIsomap must be fitted via fit(X) before transform(X_new)")

        arr = np.asarray(x_new, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D feature array, got shape {arr.shape}")

        k_eff = min(self.n_neighbors, self.landmark_geodesics_.shape[1])
        dists, nbrs = self._kdtree.query(arr, k=k_eff, workers=-1)
        if k_eff == 1:
            dists = dists[:, None]
            nbrs = nbrs[:, None]
        # Approximate geodesic distance to each landmark via min_{j in kNN(x)} (||x - x_j|| + d_G).
        # d_G: (L, N), nbrs: (M, k) -> d_ln_nbrs: (L, M, k)
        d_nbrs = self.landmark_geodesics_[:, nbrs] + dists[None, :, :]
        d_lm_new = np.min(d_nbrs, axis=2)  # shape (L, M)
        sq_new = d_lm_new * d_lm_new
        centered = -0.5 * (sq_new - self._mean_sq_landmarks[:, None])
        return (centered.T @ self._proj_pinv).astype(np.float64, copy=False)


__all__ = [
    "LandmarkIsomap",
    "dijkstra",
    "farthest_point_sampling",
]
