"""Drop-in SciPy csgraph shortest-path suite & bpath v0.3 manifold / OT / centrality engine."""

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
from ._manifold import LandmarkIsomap, farthest_point_sampling
from ._metrics import (
    betweenness_centrality,
    closeness_centrality,
    dijkstra_chunks,
    eccentricity,
    graph_diameter,
    harmonic_centrality,
)
from ._ot import (
    PowerDiagramResult,
    SemidiscreteOTResult,
    geodesic_power_diagram,
    semidiscrete_ot_potentials,
)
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
    bellman_ford,
    clear_workspace,
    dijkstra,
    dijkstra_with_potentials,
    floyd_warshall,
    johnson,
    k_nearest_csr,
    od_cost_matrix,
    reconstruct_path,
    shortest_path,
    shortest_path_p2p,
    sparse_dijkstra,
)

__version__ = "0.3.0"

__all__ = [
    "__version__",
    "BPathCSGraph",
    "CompactWorkspace",
    "LandmarkIsomap",
    "Landmarks",
    "NegativeCycleError",
    "PiecewiseLinearProfile",
    "PowerDiagramResult",
    "SemidiscreteOTResult",
    "SolveInfo",
    "SparseResult",
    "TurnRule",
    "TurnTable",
    "Workspace",
    "alt_landmarks",
    "alt_shortest_path",
    "astar_shortest_path",
    "bellman_ford",
    "betweenness_centrality",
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
    "farthest_point_sampling",
    "floyd_warshall",
    "geodesic_power_diagram",
    "graph_diameter",
    "harmonic_centrality",
    "is_patched",
    "johnson",
    "k_nearest_csr",
    "kernel_is_supported",
    "od_cost_matrix",
    "patch_scipy",
    "reconstruct_path",
    "semidiscrete_ot_potentials",
    "shortest_path",
    "shortest_path_p2p",
    "sparse_dijkstra",
    "time_dependent_dijkstra",
    "time_dependent_shortest_path",
    "turn_restricted_shortest_path",
    "unpatch_scipy",
    "use_bpath",
]
