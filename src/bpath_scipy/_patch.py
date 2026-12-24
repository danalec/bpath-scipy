"""Thread-safe monkey-patching for scipy.sparse.csgraph and scientific Python consumers."""

from __future__ import annotations

import sys
import threading
from contextlib import contextmanager

import scipy.sparse.csgraph as _csg
from scipy.sparse.csgraph import _shortest_path as _scipy_sp

from ._solver import (
    _ORIG_SCIPY_BELLMAN_FORD,
    _ORIG_SCIPY_DIJKSTRA,
    _ORIG_SCIPY_FLOYD_WARSHALL,
    _ORIG_SCIPY_JOHNSON,
    _ORIG_SCIPY_SHORTEST_PATH,
)
from ._solver import bellman_ford as _bpath_bellman_ford
from ._solver import dijkstra as _bpath_dijkstra
from ._solver import floyd_warshall as _bpath_floyd_warshall
from ._solver import johnson as _bpath_johnson
from ._solver import shortest_path as _bpath_shortest_path

_LOCK = threading.RLock()
_PATCH_STACK: list[tuple[int, bool]] = []

# Modules that do `from scipy.sparse.csgraph import shortest_path / dijkstra / ...` by value.
_CONSUMER_MODULES = (
    "sklearn.manifold._isomap",
    "sklearn.utils.graph",
    "scanpy.tools._dpt",
    "scanpy.neighbors",
)


def _sync_consumers(d_fn, sp_fn, j_fn, bf_fn, fw_fn) -> None:
    for mod_name in _CONSUMER_MODULES:
        mod = sys.modules.get(mod_name)
        if mod is None:
            continue
        if hasattr(mod, "dijkstra"):
            mod.dijkstra = d_fn  # type: ignore[attr-defined]
        if hasattr(mod, "shortest_path"):
            mod.shortest_path = sp_fn  # type: ignore[attr-defined]
        if hasattr(mod, "johnson"):
            mod.johnson = j_fn  # type: ignore[attr-defined]
        if hasattr(mod, "bellman_ford"):
            mod.bellman_ford = bf_fn  # type: ignore[attr-defined]
        if hasattr(mod, "floyd_warshall"):
            mod.floyd_warshall = fw_fn  # type: ignore[attr-defined]


def _apply_wrappers(workers: int, cache: bool) -> None:
    def _wrapped_dijkstra(
        csgraph,
        directed=True,
        indices=None,
        return_predecessors=False,
        unweighted=False,
        limit=float("inf"),
        min_only=False,
    ):
        return _bpath_dijkstra(
            csgraph,
            directed=directed,
            indices=indices,
            return_predecessors=return_predecessors,
            unweighted=unweighted,
            limit=limit,
            min_only=min_only,
            workers=workers,
            cache=cache,
        )

    def _wrapped_shortest_path(
        csgraph,
        method="auto",
        directed=True,
        return_predecessors=False,
        unweighted=False,
        overwrite=False,
        indices=None,
    ):
        return _bpath_shortest_path(
            csgraph,
            method=method,
            directed=directed,
            return_predecessors=return_predecessors,
            unweighted=unweighted,
            overwrite=overwrite,
            indices=indices,
            workers=workers,
            cache=cache,
        )

    def _wrapped_johnson(
        csgraph,
        directed=True,
        indices=None,
        return_predecessors=False,
        unweighted=False,
    ):
        return _bpath_johnson(
            csgraph,
            directed=directed,
            indices=indices,
            return_predecessors=return_predecessors,
            unweighted=unweighted,
            workers=workers,
            cache=cache,
        )

    def _wrapped_bellman_ford(
        csgraph,
        directed=True,
        indices=None,
        return_predecessors=False,
        unweighted=False,
    ):
        return _bpath_bellman_ford(
            csgraph,
            directed=directed,
            indices=indices,
            return_predecessors=return_predecessors,
            unweighted=unweighted,
            workers=workers,
            cache=cache,
        )

    def _wrapped_floyd_warshall(
        csgraph,
        directed=True,
        return_predecessors=False,
        unweighted=False,
        overwrite=False,
    ):
        return _bpath_floyd_warshall(
            csgraph,
            directed=directed,
            return_predecessors=return_predecessors,
            unweighted=unweighted,
            overwrite=overwrite,
            workers=workers,
            cache=cache,
        )

    for fn, name, orig in (
        (_wrapped_dijkstra, "dijkstra", _ORIG_SCIPY_DIJKSTRA),
        (_wrapped_shortest_path, "shortest_path", _ORIG_SCIPY_SHORTEST_PATH),
        (_wrapped_johnson, "johnson", _ORIG_SCIPY_JOHNSON),
        (_wrapped_bellman_ford, "bellman_ford", _ORIG_SCIPY_BELLMAN_FORD),
        (_wrapped_floyd_warshall, "floyd_warshall", _ORIG_SCIPY_FLOYD_WARSHALL),
    ):
        fn.__name__ = name
        fn.__qualname__ = name
        fn.__doc__ = orig.__doc__

    _csg.dijkstra = _wrapped_dijkstra
    _scipy_sp.dijkstra = _wrapped_dijkstra
    _csg.shortest_path = _wrapped_shortest_path
    _scipy_sp.shortest_path = _wrapped_shortest_path
    _csg.johnson = _wrapped_johnson
    _scipy_sp.johnson = _wrapped_johnson
    _csg.bellman_ford = _wrapped_bellman_ford
    _scipy_sp.bellman_ford = _wrapped_bellman_ford
    _csg.floyd_warshall = _wrapped_floyd_warshall
    _scipy_sp.floyd_warshall = _wrapped_floyd_warshall
    _sync_consumers(
        _wrapped_dijkstra,
        _wrapped_shortest_path,
        _wrapped_johnson,
        _wrapped_bellman_ford,
        _wrapped_floyd_warshall,
    )


def is_patched() -> bool:
    """Return ``True`` while ``scipy.sparse.csgraph`` is routed to ``bpath``."""
    with _LOCK:
        return len(_PATCH_STACK) > 0


def patch_scipy(*, workers: int = 1, cache: bool = False) -> None:
    """Route ``scipy.sparse.csgraph`` shortest-path solvers to ``bpath``."""
    with _LOCK:
        _PATCH_STACK.append((workers, cache))
        _apply_wrappers(workers, cache)


def unpatch_scipy(*, force: bool = False) -> None:
    """Pop one patch frame (or all with ``force=True``), restoring prior state."""
    with _LOCK:
        if force:
            _PATCH_STACK.clear()
        elif _PATCH_STACK:
            _PATCH_STACK.pop()

        if _PATCH_STACK:
            workers, cache = _PATCH_STACK[-1]
            _apply_wrappers(workers, cache)
        else:
            _csg.dijkstra = _ORIG_SCIPY_DIJKSTRA
            _scipy_sp.dijkstra = _ORIG_SCIPY_DIJKSTRA
            _csg.shortest_path = _ORIG_SCIPY_SHORTEST_PATH
            _scipy_sp.shortest_path = _ORIG_SCIPY_SHORTEST_PATH
            _csg.johnson = _ORIG_SCIPY_JOHNSON
            _scipy_sp.johnson = _ORIG_SCIPY_JOHNSON
            _csg.bellman_ford = _ORIG_SCIPY_BELLMAN_FORD
            _scipy_sp.bellman_ford = _ORIG_SCIPY_BELLMAN_FORD
            _csg.floyd_warshall = _ORIG_SCIPY_FLOYD_WARSHALL
            _scipy_sp.floyd_warshall = _ORIG_SCIPY_FLOYD_WARSHALL
            _sync_consumers(
                _ORIG_SCIPY_DIJKSTRA,
                _ORIG_SCIPY_SHORTEST_PATH,
                _ORIG_SCIPY_JOHNSON,
                _ORIG_SCIPY_BELLMAN_FORD,
                _ORIG_SCIPY_FLOYD_WARSHALL,
            )


@contextmanager
def use_bpath(*, workers: int = 1, cache: bool = False):
    """Context manager routing ``scipy.sparse.csgraph`` & ``scikit-learn`` Isomap to ``bpath``."""
    patch_scipy(workers=workers, cache=cache)
    try:
        yield
    finally:
        unpatch_scipy()
