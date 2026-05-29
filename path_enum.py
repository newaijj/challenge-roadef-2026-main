"""
Phase 2: Compute ECMP flow fractions for each (s,t) pair at each timestep.

Provides compute_ecmp_fractions(network, scenario) -> (flow_fractions_by_time, shortest_dist)

flow_fractions_by_time: dict timestep -> dict[(s,t)] -> dict[(u,v) -> float]
  For each ordered pair (s,t) and each timestep, maps each traversed edge (u,v)
  to the fraction of a unit flow from s to t that passes through (u,v) under
  ECMP shortest-path forwarding on the network at that timestep (i.e. in graph Gt).
  These are the split coefficients r(s, t, (u,v), timestep) from the problem statement.
  Edges with zero flow are omitted; pairs (s,t) with no path are omitted.

shortest_dist: dict[(s,t)] -> float
  Shortest-path distance from s to t on the base graph (timestep 0, no failures).
"""
from typing import Dict, Tuple, List
import heapq
import math
import pickle


def save_ecmp_cache(flow_fractions_by_time, shortest_dist, cache_path: str) -> None:
    """Persist Phase 2 outputs to a pickle file."""
    with open(cache_path, 'wb') as f:
        pickle.dump({'flow_fractions': flow_fractions_by_time,
                     'shortest_dist': shortest_dist}, f,
                    protocol=pickle.HIGHEST_PROTOCOL)


def load_ecmp_cache(cache_path: str):
    """Load Phase 2 outputs from a pickle file.

    Returns:
        (flow_fractions_by_time, shortest_dist)
    """
    with open(cache_path, 'rb') as f:
        data = pickle.load(f)
    return data['flow_fractions'], data['shortest_dist']


def _dijkstra(nodes, adj, source):
    dist = {node: math.inf for node in nodes}
    dist[source] = 0.0
    pq = [(0.0, source)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for (v, w, _link_id) in adj.get(u, []):
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (nd, v))
    return dist


def _ecmp_fractions_for_pair(edge_info, dist_from_s, dist_to_t, s, t, blocked):
    """Compute ECMP flow fractions for a unit flow from s to t on graph Gt.

    Builds the forwarding graph FG(s,t) — all edges on any shortest path from
    s to t in Gt — then propagates unit flow from s in topological order,
    splitting equally at each node among its outgoing FG edges (ECMP rule).

    Returns a dict mapping (u, v) -> fraction of unit flow through that edge.
    Returns {} if t is unreachable from s or s == t.
    """
    if s == t:
        return {}
    d_st = dist_from_s.get(t, math.inf)
    if d_st == math.inf:
        return {}

    # Build forwarding graph: edge (u,v) is in FG(s,t) iff it is on a shortest path.
    # Since weights are positive, dist_from_s strictly increases along any FG edge,
    # so the FG is a DAG and topological order = ascending dist_from_s.
    fg_out = {}  # node -> [outgoing neighbor nodes in FG(s,t)]
    for (u, v), (link_id, w_uv) in edge_info.items():
        if link_id in blocked:
            continue
        if dist_from_s.get(u, math.inf) + w_uv + dist_to_t.get(v, math.inf) == d_st:
            fg_out.setdefault(u, []).append(v)

    if not fg_out:
        return {}

    # Collect all nodes that appear in FG(s,t)
    relevant = set(fg_out.keys())
    for nbrs in fg_out.values():
        relevant.update(nbrs)

    # Topological order by ascending distance from s
    sorted_nodes = sorted(relevant, key=lambda n: dist_from_s.get(n, math.inf))

    # Propagate unit flow: at each node split equally among FG outgoing edges (ECMP)
    flow_at_node = {s: 1.0}
    edge_fraction = {}

    for node in sorted_nodes:
        f = flow_at_node.get(node, 0.0)
        if f == 0.0:
            continue
        nbrs = fg_out.get(node, [])
        if not nbrs:
            continue
        f_each = f / len(nbrs)
        for v in nbrs:
            edge_fraction[(node, v)] = edge_fraction.get((node, v), 0.0) + f_each
            flow_at_node[v] = flow_at_node.get(v, 0.0) + f_each

    return edge_fraction


def compute_ecmp_fractions(network, scenario):
    """Compute ECMP flow fractions for each (s,t) pair at each timestep.

    For each timestep t and each ordered pair of vertices (s, t_node), computes
    how a unit flow from s to t_node is split across the network edges under
    ECMP shortest-path forwarding on graph Gt (the network with interventions
    at timestep t applied).

    The returned fractions are the split coefficients r(s, t_node, (u,v), tstep)
    from the problem statement. They satisfy:
        sum over (u,v) with u==s of fraction[(u,v)] == 1  (for reachable pairs)
        sum over (u,v) with v==t_node of fraction[(u,v)] == 1

    Args:
        network: Network object with .nodes and .links attributes.
        scenario: Scenario object with .budget and .get_blocked_links(t) method.

    Returns:
        flow_fractions_by_time: dict timestep -> dict[(s,t)] -> dict[(u,v) -> float]
        shortest_dist: dict[(s,t)] -> float  (distances on the base graph, t=0)
    """
    nodes = network.nodes

    # Build forward adjacency, reverse adjacency, and edge metadata
    adj = {node: [] for node in nodes}
    rev_adj = {node: [] for node in nodes}
    edge_info = {}  # (u,v) -> (link_id, weight)
    for link in network.links:
        adj[link.from_node].append((link.to_node, link.metric, link.id))
        rev_adj[link.to_node].append((link.from_node, link.metric, link.id))
        edge_info[(link.from_node, link.to_node)] = (link.id, link.metric)

    # All-pairs shortest distances on the base graph (no interventions)
    dist_from = {s: _dijkstra(nodes, adj, s) for s in nodes}
    dist_to = {t: _dijkstra(nodes, rev_adj, t) for t in nodes}

    shortest_dist = {
        (s, t): dist_from[s].get(t, math.inf)
        for s in nodes for t in nodes
    }

    # Determine number of timesteps from scenario budget
    try:
        num_time_slots = max((b.timestep for b in scenario.budget), default=0) + 1
    except Exception:
        num_time_slots = 1
    if num_time_slots <= 0:
        num_time_slots = 1

    flow_fractions_by_time = {}
    for tstep in range(num_time_slots):
        blocked = (
            scenario.get_blocked_links(tstep)
            if hasattr(scenario, 'get_blocked_links') else set()
        )

        if blocked:
            # Recompute all-pairs distances on Gt (with interventions applied)
            adj_t = {node: [] for node in nodes}
            rev_adj_t = {node: [] for node in nodes}
            for link in network.links:
                if link.id in blocked:
                    continue
                adj_t[link.from_node].append((link.to_node, link.metric, link.id))
                rev_adj_t[link.to_node].append((link.from_node, link.metric, link.id))
            dist_from_t = {s: _dijkstra(nodes, adj_t, s) for s in nodes}
            dist_to_t = {t: _dijkstra(nodes, rev_adj_t, t) for t in nodes}
        else:
            dist_from_t = dist_from
            dist_to_t = dist_to

        per_pair = {}
        for s in nodes:
            for t in nodes:
                if s == t:
                    continue
                fractions = _ecmp_fractions_for_pair(
                    edge_info, dist_from_t[s], dist_to_t[t], s, t, blocked
                )
                if fractions:
                    per_pair[(s, t)] = fractions

        flow_fractions_by_time[tstep] = per_pair

    return flow_fractions_by_time, shortest_dist
