"""
Phase 3: CPLEX-based solver

Builds a MIP with binary edge-use variables `y[d,t,(u,v)]`, flow conservation,
segment limits, capacity constraints and minimizes the maximum link utilization `u_max`.

Requires the `cplex` Python package (native CPLEX API).
"""

from typing import Dict, Tuple, Set, List
import math
try:
    import cplex
    from cplex import SparsePair
    HAS_CPLEX = True
except Exception:
    cplex = None
    SparsePair = None
    HAS_CPLEX = False


class CPLEXSolver:
    def __init__(self, network, traffic_matrix, scenario, time_limit: int = 300):
        self.network = network
        self.traffic = traffic_matrix
        self.scenario = scenario
        self.time_limit = time_limit

    def build_and_solve(self, valid_edges_by_time, shortest_dist):
        """Builds the CPLEX model and solves it.

        Args:
            valid_edges_by_time: dict timestep -> dict[(s,t)] -> set of (u,v)
            shortest_dist: dict[(s,t)] -> float

        Returns:
            edge_selection: dict[(d_idx, t)] -> set of (u,v) selected
        """
        net = self.network
        tm = self.traffic
        scen = self.scenario

        if not HAS_CPLEX:
            raise RuntimeError("CPLEX Python API (cplex) is not installed. Install the 'cplex' package to use the solver.")

        cpx = cplex.Cplex()
        cpx.set_results_stream(None)
        cpx.set_log_stream(None)
        cpx.parameters.timelimit.set(self.time_limit)

        # Create mapping of links (u,v) -> link object
        link_map = {(link.from_node, link.to_node): link for link in net.links}

        # Variables: y_d_t_u_v for each demand d, time t, and allowed edge
        y_vars = {}
        y_names = []
        y_types = []
        for d_idx, demand in enumerate(tm.demands):
            s = demand.source
            t = demand.target
            for timestep in range(tm.num_time_slots):
                per_pair = valid_edges_by_time.get(timestep, {})
                allowed = per_pair.get((s, t), set())
                for (u, v) in allowed:
                    name = f"y_d{d_idx}_t{timestep}_e_{u}_{v}"
                    y_vars[(d_idx, timestep, u, v)] = name
                    y_names.append(name)
                    y_types.append(cplex.Cplex().variables.type.binary)

        if not y_names:
            # No feasible routing edges found; return empty selection
            return {}

        cpx.variables.add(names=y_names, types=y_types)

        # u_max variable
        cpx.variables.add(names=["u_max"], lb=[0.0], ub=[cplex.infinity], types=[cplex.Cplex().variables.type.continuous])

        # Flow conservation constraints per demand per timestep
        for d_idx, demand in enumerate(tm.demands):
            s = demand.source
            t = demand.target
            for timestep in range(tm.num_time_slots):
                per_pair = valid_edges_by_time.get(timestep, {})
                allowed = per_pair.get((s, t), set())
                # build outgoing/incoming lists per node
                nodes = net.nodes
                for node in nodes:
                    row_vars = []
                    row_coefs = []
                    for (u, v) in allowed:
                        varname = y_vars.get((d_idx, timestep, u, v))
                        if varname is None:
                            continue
                        if u == node:
                            row_vars.append(varname)
                            row_coefs.append(1.0)
                        if v == node:
                            row_vars.append(varname)
                            row_coefs.append(-1.0)
                    # RHS: 1 if node==s, -1 if node==t, else 0
                    rhs = 1.0 if node == s else (-1.0 if node == t else 0.0)
                    # If there are no vars touching this node, skip adding trivial 0=rhs
                    if not row_vars:
                        if abs(rhs) > 1e-9:
                            # infeasible — demand cannot be satisfied
                            pass
                        continue
                    cpx.linear_constraints.add(lin_expr=[SparsePair(row_vars, row_coefs)], senses=["E"], rhs=[rhs])

                # segment limit: sum y <= max_segments
                seg_limit = scen.max_segments if hasattr(scen, 'max_segments') else None
                if seg_limit is not None:
                    seg_vars = []
                    seg_coefs = []
                    for (u, v) in allowed:
                        varname = y_vars.get((d_idx, timestep, u, v))
                        if varname is None:
                            continue
                        seg_vars.append(varname)
                        seg_coefs.append(1.0)
                    if seg_vars:
                        cpx.linear_constraints.add(lin_expr=[SparsePair(seg_vars, seg_coefs)], senses=["L"], rhs=[seg_limit])

        # Capacity / u_max constraints: for each link and timestep
        for timestep in range(tm.num_time_slots):
            per_pair = valid_edges_by_time.get(timestep, {})
            # For each physical link (u,v)
            for link in net.links:
                u = link.from_node
                v = link.to_node
                # collect all y variables that use this link at this timestep
                row_vars = []
                row_coefs = []
                for d_idx, demand in enumerate(tm.demands):
                    s = demand.source
                    t = demand.target
                    allowed = per_pair.get((s, t), set())
                    if (u, v) not in allowed:
                        continue
                    varname = y_vars.get((d_idx, timestep, u, v))
                    if varname is None:
                        continue
                    # coef is traffic volume at this timestep
                    vol = tm.get_demand_traffic(d_idx, timestep)
                    row_vars.append(varname)
                    row_coefs.append(vol)

                if not row_vars:
                    # No flow possible on this link at this timestep — constraint reduces to 0 <= capacity * u_max
                    # but that's always satisfied; skip
                    continue

                # Build constraint: sum(vol * y) - capacity * u_max <= 0
                row_vars.append("u_max")
                row_coefs.append(-link.capacity)
                cpx.linear_constraints.add(lin_expr=[SparsePair(row_vars, row_coefs)], senses=["L"], rhs=[0.0])

        # Objective: minimize u_max
        cpx.objective.set_sense(cpx.objective.sense.minimize)
        cpx.objective.set_linear([("u_max", 1.0)])

        # Solve
        cpx.solve()

        # Extract solution
        sol = cpx.solution
        edge_selection = {}
        if sol.get_status() in [1, 101, 102, 103, 4, 0]:
            # retrieve y var values
            for (key, name) in y_vars.items():
                val = sol.get_values(name)
                if val >= 0.5:
                    d_idx, timestep, u, v = key
                    edge_selection.setdefault((d_idx, timestep), set()).add((u, v))

        return edge_selection
