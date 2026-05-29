"""
Waypoint filtering: restrict candidate waypoint nodes per demand.

Two optional, composable filters:

1. Centrality-based (--centrality-k K)
   Keeps the top-K nodes by directed weighted betweenness centrality.
   The same set is shared across all demands (global filter).
   Source and target of each demand are always added back.

2. Stretch bounding (--stretch S, S >= 0)
   For demand (src, tgt) with shortest-path distance d*, only nodes v
   with  d(src,v) + d(v,tgt) <= (1 + S) * d*  are kept as waypoints.
   This is per-demand and naturally discards detour-heavy relay nodes.

When both are active the intersection is used (plus the mandatory nodes).

Usage:
    from waypoint_filter import compute_waypoint_sets

    waypoint_sets = compute_waypoint_sets(
        demands=traffic.demands,
        nodes=network.nodes,
        dist_from=dist_from,   # {src: {node: dist}}  (all-pairs, base graph)
        dist_to=dist_to,       # {tgt: {node: dist}}
        centrality_k=20,       # None to disable
        stretch_factor=0.5,    # None to disable (0.0 = on-path only, 0.5 = 50% detour)
    )
    # waypoint_sets: dict  d_idx -> frozenset of valid node labels
"""

from __future__ import annotations

import heapq
import math
from typing import Dict, FrozenSet, List, Optional, Set


# ---------------------------------------------------------------------------
# Betweenness centrality (Brandes' algorithm, weighted directed graph)
# ---------------------------------------------------------------------------

def _brandes_betweenness(
    nodes: List,
    adj: Dict,           # node -> [(neighbour, weight)]
) -> Dict:
    """Directed weighted betweenness centrality via Brandes' algorithm.

    Uses Dijkstra per source so it handles arbitrary non-negative weights.
    Complexity: O(V * (V + E) log V).

    Returns:
        dict  node -> betweenness score (un-normalised)
    """
    betweenness: Dict = {v: 0.0 for v in nodes}

    for s in nodes:
        # --- Dijkstra from s, tracking #shortest-paths (sigma) and preds ---
        dist = {v: math.inf for v in nodes}
        sigma = {v: 0 for v in nodes}
        pred: Dict[object, List] = {v: [] for v in nodes}
        dist[s] = 0.0
        sigma[s] = 1
        visited_order: List = []

        pq = [(0.0, id(s), s)]   # (dist, tie-break, node)
        settled: Set = set()

        while pq:
            d, _, u = heapq.heappop(pq)
            if u in settled:
                continue
            settled.add(u)
            visited_order.append(u)
            for (v, w) in adj.get(u, []):
                nd = d + w
                if nd < dist[v] - 1e-10:
                    dist[v] = nd
                    sigma[v] = sigma[u]
                    pred[v] = [u]
                    heapq.heappush(pq, (nd, id(v), v))
                elif abs(nd - dist[v]) < 1e-10 and u not in pred[v]:
                    sigma[v] += sigma[u]
                    pred[v].append(u)

        # --- Back-propagation ---
        delta = {v: 0.0 for v in nodes}
        for w in reversed(visited_order):
            for v in pred[w]:
                if sigma[w] > 0:
                    delta[v] += (sigma[v] / sigma[w]) * (1.0 + delta[w])
            if w != s:
                betweenness[w] += delta[w]

    return betweenness


def compute_betweenness(network) -> Dict:
    """Compute directed weighted betweenness centrality for all nodes.

    Args:
        network: Network object with .nodes and .links.

    Returns:
        dict  node -> betweenness score
    """
    adj: Dict = {n: [] for n in network.nodes}
    for link in network.links:
        adj[link.from_node].append((link.to_node, link.metric))

    return _brandes_betweenness(network.nodes, adj)


# ---------------------------------------------------------------------------
# Per-filter helpers
# ---------------------------------------------------------------------------

def _top_k_by_centrality(betweenness: Dict, k: int) -> FrozenSet:
    """Return the k nodes with the highest betweenness scores."""
    ranked = sorted(betweenness.keys(), key=lambda v: betweenness[v], reverse=True)
    return frozenset(ranked[:k])


def _stretch_valid_nodes(
    src,
    tgt,
    nodes: List,
    dist_from: Dict,   # dist_from[u][v] = distance from u to v
    dist_to: Dict,     # dist_to[v][u]   = distance from u to v (reverse Dijkstra)
    stretch_factor: float,
) -> FrozenSet:
    """Nodes v on a path from src to tgt within (1+stretch)*d(src,tgt)."""
    d_st = dist_from.get(src, {}).get(tgt, math.inf)
    if d_st == math.inf:
        # No path exists — allow all nodes so the solver can still try
        return frozenset(nodes)

    threshold = (1.0 + stretch_factor) * d_st
    valid: Set = set()
    for v in nodes:
        d_sv = dist_from.get(src, {}).get(v, math.inf)
        d_vt = dist_to.get(tgt, {}).get(v, math.inf)
        if d_sv + d_vt <= threshold + 1e-9:
            valid.add(v)
    return frozenset(valid)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compute_waypoint_sets(
    demands,
    nodes: List,
    dist_from: Dict,
    dist_to: Dict,
    centrality_k: Optional[int] = None,
    stretch_factor: Optional[float] = None,
    network=None,          # required if centrality_k is not None
    betweenness: Optional[Dict] = None,  # pre-computed; avoids re-computation
) -> Dict[int, FrozenSet]:
    """Compute per-demand valid waypoint node sets.

    Args:
        demands:        list of Demand objects (with .source, .target)
        nodes:          list of all node labels
        dist_from:      {u: {v: float}}  all-pairs forward distances (base graph)
        dist_to:        {v: {u: float}}  all-pairs reverse distances  (base graph)
        centrality_k:   if set, keep only top-k nodes by betweenness; None = disabled
        stretch_factor: if set (>=0), keep only nodes within (1+factor)*d* of the
                        direct path; None = disabled
        network:        Network object; required when centrality_k is not None and
                        betweenness is not pre-supplied
        betweenness:    pre-computed betweenness dict; avoids re-computation

    Returns:
        dict  d_idx (int) -> frozenset of valid node labels.
        When both filters are disabled the dict is empty (caller interprets
        empty dict as "all nodes valid").
    """
    if centrality_k is None and stretch_factor is None:
        return {}   # sentinel: no filtering

    all_nodes = frozenset(nodes)

    # --- Centrality filter (global, same set for every demand) ---
    if centrality_k is not None:
        if betweenness is None:
            if network is None:
                raise ValueError("network must be supplied to compute betweenness")
            print(f"  Computing betweenness centrality for {len(nodes)} nodes...")
            betweenness = compute_betweenness(network)
        centrality_nodes = _top_k_by_centrality(betweenness, centrality_k)
        print(f"  Centrality filter: keeping top-{centrality_k} nodes "
              f"(out of {len(nodes)}): "
              f"{sorted(centrality_nodes)[:10]}{'...' if len(centrality_nodes) > 10 else ''}")
    else:
        centrality_nodes = None

    waypoint_sets: Dict[int, FrozenSet] = {}

    for d_idx, demand in enumerate(demands):
        src = demand.source
        tgt = demand.target

        # Start from centrality set (or all nodes)
        if centrality_nodes is not None:
            candidate = centrality_nodes
        else:
            candidate = all_nodes

        # Intersect with stretch filter
        if stretch_factor is not None:
            stretch_nodes = _stretch_valid_nodes(
                src, tgt, nodes, dist_from, dist_to, stretch_factor
            )
            candidate = candidate & stretch_nodes

        # Always include src and tgt so the trivial (no-waypoint) route is feasible
        # and the monotone constraint on tgt can always be satisfied.
        candidate = candidate | {src, tgt}

        waypoint_sets[d_idx] = frozenset(candidate)

    if demands:
        sizes = [len(s) for s in waypoint_sets.values()]
        print(f"  Waypoint filter: avg {sum(sizes)/len(sizes):.1f} nodes/demand "
              f"(min {min(sizes)}, max {max(sizes)}, total {len(nodes)})")

    return waypoint_sets
