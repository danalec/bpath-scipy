"""Drop-in SciPy csgraph.{dijkstra, shortest_path, johnson} & bpath v0.2 suite."""

from __future__ import annotations

from bpath_py import (
    CompactWorkspace,
    Landmarks,
    PiecewiseLinearProfile,
    SolveInfo,
    SparseResult,
    TurnRule,
    TurnTable,
    Workspace,
    detected_kernel,
    kernel_is_supported,
)
from scipy.sparse.csgraph import NegativeCycleError

from ._convert import BPathCSGraph, clear_cache
from ._metrics import closeness_centrality, dijkstra_chunks, eccentricity, graph_diameter
from ._patch import is_patched, patch_scipy, unpatch_scipy, use_bpath
from ._routing import (
    alt_landmarks,
    alt_shortest_path,
    astar_shortest_path,
    bidirectional_shortest_path,
    compact_dijkstra,
    compact_shortest_path_p2p,
    compact_sparse_dijkstra,
    compact_voronoi,
    time_dependent_dijkstra,
    time_dependent_shortest_path,
    turn_restricted_shortest_path,
)
from ._solver import (
    clear_workspace,
    dijkstra,
    dijkstra_with_potentials,
    johnson,
    k_nearest_csr,
    reconstruct_path,
    shortest_path,
    shortest_path_p2p,
    sparse_dijkstra,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "BPathCSGraph",
    "CompactWorkspace",
    "Landmarks",
    "NegativeCycleError",
    "PiecewiseLinearProfile",
    "SolveInfo",
    "SparseResult",
    "TurnRule",
    "TurnTable",
    "Workspace",
    "alt_landmarks",
    "alt_shortest_path",
    "astar_shortest_path",
    "bidirectional_shortest_path",
    "clear_cache",
    "clear_workspace",
    "closeness_centrality",
    "compact_dijkstra",
    "compact_shortest_path_p2p",
    "compact_sparse_dijkstra",
    "compact_voronoi",
    "detected_kernel",
    "dijkstra",
    "dijkstra_chunks",
    "dijkstra_with_potentials",
    "eccentricity",
    "graph_diameter",
    "is_patched",
    "johnson",
    "k_nearest_csr",
    "kernel_is_supported",
    "patch_scipy",
    "reconstruct_path",
    "shortest_path",
    "shortest_path_p2p",
    "sparse_dijkstra",
    "time_dependent_dijkstra",
    "time_dependent_shortest_path",
    "turn_restricted_shortest_path",
    "unpatch_scipy",
    "use_bpath",
]
