"""
Phase 4: Solution Reconstruction & Format Conversion

Reconstruct srpaths.json from edge-flow variables y[d][t][u][v] and provide helpers
for validating and saving solutions.
"""

import json
from typing import Dict, List, Tuple, Set


def reconstruct_path_from_edges(source: str, target: str, selected_edges: Set[Tuple[str,str]]) -> List[str]:
    """Reconstruct path waypoints from selected directed edges.

    Args:
        source: source node id
        target: target node id
        selected_edges: set of (u,v) tuples where edge is selected

    Returns:
        List of node ids representing the path from source to target (inclusive)

    Raises:
        ValueError if path cannot be reconstructed or loops are detected
    """
    # Handle empty selection: return trivial path
    if not selected_edges:
        if source == target:
            return [source]
        return [source, target]

    # Build adjacency map
    adj = {}
    for (u, v) in selected_edges:
        adj.setdefault(u, []).append(v)

    path = [source]
    current = source
    visited = set([source])
    max_hops = len(selected_edges) + 5
    hops = 0

    while current != target and hops <= max_hops:
        hops += 1
        neighbors = adj.get(current, [])
        if not neighbors:
            raise ValueError(f"No outgoing selected edge from {current}; cannot reconstruct path")
        # If multiple neighbors, choose the one not yet visited (prefers simple path)
        next_node = None
        for n in neighbors:
            if n not in visited:
                next_node = n
                break
        if next_node is None:
            # All neighbors visited — fallback to first neighbor (may indicate cycle)
            next_node = neighbors[0]
        if next_node in visited and next_node != target:
            raise ValueError(f"Cycle detected while reconstructing path at node {next_node}")
        path.append(next_node)
        visited.add(next_node)
        current = next_node

    if current != target:
        raise ValueError(f"Failed to reach target {target} from source {source}")

    return path


def format_srpaths(srpaths: List[Dict]) -> Dict:
    """Wrap srpaths list into top-level dict for JSON serialization."""
    return {"srpaths": srpaths}


def save_srpaths(srpaths: List[Dict], output_file: str) -> None:
    obj = format_srpaths(srpaths)
    with open(output_file, 'w') as f:
        json.dump(obj, f, indent=2)


def validate_srpaths(srpaths: List[Dict], num_demands: int, num_time_slots: int) -> None:
    """Basic validation of srpaths structure."""
    seen = set()
    for entry in srpaths:
        d = entry.get('d')
        t = entry.get('t')
        if d is None or t is None or 'w' not in entry:
            raise ValueError('srpaths entry missing required fields')
        if not (0 <= d < num_demands):
            raise ValueError(f'Demand index out of range: {d}')
        if not (0 <= t < num_time_slots):
            raise ValueError(f'Time slot out of range: {t}')
        if (d, t) in seen:
            raise ValueError(f'Duplicate srpaths entry for demand {d}, time {t}')
        seen.add((d, t))

    # Ensure complete coverage
    for d in range(num_demands):
        for t in range(num_time_slots):
            if (d, t) not in seen:
                raise ValueError(f'Missing srpaths entry for demand {d}, time {t}')


def build_srpaths_from_waypoints(segment_paths: Dict[Tuple[int, int], list]) -> List[Dict]:
    """Build srpaths list from waypoint sequences returned by the waypoint solver.

    Args:
        segment_paths: dict (d_idx, t) -> list of vertex labels [source, w1, ..., target]

    Returns:
        List of srpaths entries with keys 'd', 't', 'w'
    """
    srpaths = []
    for (d, t), waypoints in segment_paths.items():
        srpaths.append({'d': d, 't': t, 'w': waypoints})
    return srpaths


def build_srpaths_from_edge_selection(edge_selection: Dict[Tuple[int,int], Set[Tuple[str,str]]], demands_info: List[Tuple[str,str]]) -> List[Dict]:
    """
    Build srpaths list from edge selection mapping.

    Args:
        edge_selection: mapping (d, t) -> set of selected edges (u,v)
        demands_info: list of (source, target) tuples indexed by demand index

    Returns:
        List of srpaths entries
    """
    srpaths = []
    for (d, t), edges in edge_selection.items():
        source, target = demands_info[d]
        path = reconstruct_path_from_edges(source, target, edges)
        # Waypoints in srpaths format: full path including source and target
        srpaths.append({
            'd': d,
            't': t,
            'w': path
        })
    return srpaths
