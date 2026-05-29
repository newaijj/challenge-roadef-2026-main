"""
Phase 3: CPLEX-based MIP solver using waypoint formulation.

Decision variable x[d,t,k,v] in {0,1}: position k in the segment path for
demand d at timestep t is vertex v. Positions:
  0          : source (implicit, not a variable)
  1..max_seg-1 : intermediate waypoints (variables)
  max_seg    : target (implicit, not a variable)

A path shorter than max_seg segments is encoded by setting positions from the
first target occurrence onward all equal to demand's target vertex. A monotone
constraint enforces this: x[d,t,k+1,target] >= x[d,t,k,target].

Middle-segment auxiliary z[d,t,k,u,v] in {0,1} linearises x[d,t,k,u]*x[d,t,k+1,v]
for k=1..max_seg-2. Boundary segments (k=0 and k=max_seg-1) have one fixed
endpoint, so their load contribution is already linear in x.

z is linked to x via marginal (transportation-polytope) constraints rather than
McCormick triplets:
  sum_v z[d,t,k,u,v] = x[d,t,k,u]    for each u   (row marginals)
  sum_u z[d,t,k,u,v] = x[d,t,k+1,v]  for each v   (column marginals)
These 2N constraints per (d,t,k) replace the 3*(P+1) McCormick constraints and
give the convex hull of the bilinear set exactly, since x is one-hot and z is
a rank-1 outer product of two one-hot vectors (transportation polytope).
Complexity: O(N) constraints per (d,t,k) vs O(N^2) for McCormick.

x[d,t,k,*] variables are declared as SOS1 sets so CPLEX branches by choosing
which element is 1 rather than rounding each binary independently.

Load on arc a from demand d at time t:
  traffic(d,t) * (
    sum_v  r(source_d, v, a, t) * x[d,t,1,v]            # segment 0
    + sum_{k=1..max_seg-2} sum_{u,v} r(u,v,a,t) * z[d,t,k,u,v]  # middle
    + sum_u  r(u, target_d, a, t) * x[d,t,max_seg-1,u]  # last segment
  ) / c(a)  <=  u_max

Budget (t=0 -> t=1): counts active-segment insertions + deletions, matching
  sum_{d,i,j} |x^{d,0}_{ij} - x^{d,1}_{ij}|
from the problem statement. Linearised with auxiliary continuous variables
alpha (for boundary positions) and gamma (for middle z variables).

Returns:
  dict[(d_idx, t)] -> list of vertex labels [source, w1, ..., target]
"""

from typing import Dict, Tuple
from collections import defaultdict
import math
import time

try:
    import cplex
    from cplex import SparsePair
    HAS_CPLEX = True
except Exception:
    cplex = None
    SparsePair = None
    HAS_CPLEX = False

_BIN = 'B'
_CON = 'C'


class CPLEXSolver:
    def __init__(self, network, traffic_matrix, scenario, time_limit: int = 60):
        self.network = network
        self.traffic = traffic_matrix
        self.scenario = scenario
        self.time_limit = time_limit

    def build_and_solve(self, flow_fractions_by_time, _shortest_dist=None):
        """Build and solve the waypoint MIP.

        Args:
            flow_fractions_by_time: dict t -> dict[(s,t_node)] -> dict[(u,v)->float]
                ECMP split coefficients r(s,t_node,(u,v),t) from path_enum.py
            shortest_dist: dict[(s,t_node)] -> float  (unused here but kept for API compat)

        Returns:
            dict[(d_idx, t)] -> list of vertex labels [source, w1, ..., target]
        """
        if not HAS_CPLEX:
            raise RuntimeError(
                "CPLEX Python API not installed. Install 'cplex' to use the solver."
            )

        net = self.network
        tm = self.traffic
        scen = self.scenario
        max_seg = scen.max_segments  # e.g. 6
        nodes = net.nodes
        num_t = tm.num_time_slots

        _t0 = time.perf_counter()

        cpx = cplex.Cplex()
        cpx.set_results_stream(None)
        cpx.set_log_stream(None)
        cpx.parameters.timelimit.set(self.time_limit)

        # # Accept solutions within 1% of optimal (tight enough for MLU minimisation)
        # cpx.parameters.mip.tolerances.mipgap.set(0.01)
        # Emphasise finding feasible solutions fast over proving optimality
        cpx.parameters.emphasis.mip.set(1)
        # Aggressive MIR cuts (very effective for 0-1 polytopes with equality rows)
        cpx.parameters.mip.cuts.mircut.set(2)
        # # Polish the incumbent solution once the gap falls below 5%
        # cpx.parameters.mip.polishafter.mipgap.set(0.05)

        # ------------------------------------------------------------------ #
        # Pre-compute valid (u,v) ECMP pairs per timestep                     #
        # ------------------------------------------------------------------ #
        valid_pairs = {t: set(flow_fractions_by_time.get(t, {}).keys())
                       for t in range(num_t)}

        # ------------------------------------------------------------------ #
        # Collect all variable names before adding them to CPLEX              #
        # ------------------------------------------------------------------ #
        _t_var_collect_start = time.perf_counter()
        var_names, var_types, var_lb, var_ub = [], [], [], []

        # x[d,t,k,v]  for k in 1..max_seg-1
        x = {}  # (d,t,k,v) -> name
        for d_idx, demand in enumerate(tm.demands):
            for t in range(num_t):
                for k in range(1, max_seg):
                    for v in nodes:
                        name = f"x_{d_idx}_{t}_{k}_{v}"
                        x[(d_idx, t, k, v)] = name
                        var_names.append(name); var_types.append(_BIN)
                        var_lb.append(0.0); var_ub.append(1.0)

        # z[d,t,k,u,v]  for k in 1..max_seg-2, (u,v) in valid ECMP pairs or null
        # Declared as continuous [0,1]: with marginal constraints the LP relaxation
        # forces z to {0,1} at any integer x solution, so no branching on z is needed.
        z = {}  # (d,t,k,u,v) -> name
        for d_idx, demand in enumerate(tm.demands):
            tgt = demand.target
            for t in range(num_t):
                pairs = valid_pairs[t] | {(tgt, tgt)}
                for k in range(1, max_seg - 1):
                    for (u, v) in pairs:
                        name = f"z_{d_idx}_{t}_{k}_{u}_{v}"
                        z[(d_idx, t, k, u, v)] = name
                        var_names.append(name); var_types.append(_CON)
                        var_lb.append(0.0); var_ub.append(1.0)

        # Budget auxiliary variables (only when there are 2+ timesteps with budget)
        # alpha1[d,v]     : |x[d,0,1,v]         - x[d,1,1,v]|
        # alpha_L[d,u]    : |x[d,0,max_seg-1,u] - x[d,1,max_seg-1,u]|  for u!=target
        # gamma[d,k,u,v]  : |z[d,0,k,u,v]       - z[d,1,k,u,v]|        for (u,v)!=(tgt,tgt)
        alpha1 = {}
        alpha_L = {}
        gamma = {}
        budget_active = (num_t > 1 and scen.get_budget(1) is not None)

        if budget_active:
            for d_idx, demand in enumerate(tm.demands):
                tgt = demand.target
                for v in nodes:
                    name = f"a1_{d_idx}_{v}"
                    alpha1[(d_idx, v)] = name
                    var_names.append(name); var_types.append(_CON)
                    var_lb.append(0.0); var_ub.append(1.0)
                for u in nodes:
                    if u == tgt:
                        continue
                    name = f"aL_{d_idx}_{u}"
                    alpha_L[(d_idx, u)] = name
                    var_names.append(name); var_types.append(_CON)
                    var_lb.append(0.0); var_ub.append(1.0)
                # gamma only for non-null pairs, combine valid pairs from both timesteps
                all_pairs_d = set()
                for t in range(num_t):
                    all_pairs_d |= valid_pairs[t]
                for k in range(1, max_seg - 1):
                    for (u, v) in all_pairs_d:  # excludes (tgt,tgt) by definition
                        name = f"g_{d_idx}_{k}_{u}_{v}"
                        gamma[(d_idx, k, u, v)] = name
                        var_names.append(name); var_types.append(_CON)
                        var_lb.append(0.0); var_ub.append(1.0)

        # u_max
        var_names.append("u_max"); var_types.append(_CON)
        var_lb.append(0.0); var_ub.append(cplex.infinity)

        _t_var_add_start = time.perf_counter()
        cpx.variables.add(names=var_names, types=var_types, lb=var_lb, ub=var_ub)
        _t_sos_start = time.perf_counter()

        # SOS1 on x[d,t,k,*]: exactly one node per waypoint position.
        # Tells CPLEX to branch by choosing which element is 1, not by rounding each bit.
        for d_idx in range(len(tm.demands)):
            for t in range(num_t):
                for k in range(1, max_seg):
                    names = [x[(d_idx, t, k, v)] for v in nodes]
                    weights = list(range(1, len(names) + 1))
                    cpx.SOS.add(type="1",
                                SOS=SparsePair(ind=names, val=weights))

        # ------------------------------------------------------------------ #
        # Constraints                                                          #
        # ------------------------------------------------------------------ #
        _t_con_collect_start = time.perf_counter()
        lhs_list, senses_list, rhs_list = [], [], []

        def add(ind, coefs, sense, rhs):
            lhs_list.append(SparsePair(ind, coefs))
            senses_list.append(sense)
            rhs_list.append(rhs)

        for d_idx, demand in enumerate(tm.demands):
            tgt = demand.target
            for t in range(num_t):
                # 1. Waypoint uniqueness: sum_v x[d,t,k,v] = 1
                for k in range(1, max_seg):
                    ind = [x[(d_idx, t, k, v)] for v in nodes]
                    add(ind, [1.0] * len(ind), 'E', 1.0)

                # 2. Monotone: x[d,t,k+1,tgt] >= x[d,t,k,tgt]
                for k in range(1, max_seg - 1):
                    add([x[(d_idx, t, k + 1, tgt)], x[(d_idx, t, k, tgt)]],
                        [1.0, -1.0], 'G', 0.0)

                # 3. Marginal constraints for z: replaces McCormick triplets.
                # For one-hot x, z[d,t,k,u,v] = x[d,t,k,u]*x[d,t,k+1,v] iff
                #   sum_v z[d,t,k,u,v] = x[d,t,k,u]   for each u
                #   sum_u z[d,t,k,u,v] = x[d,t,k+1,v] for each v
                # These give the convex hull of the bilinear set (transportation polytope),
                # tightening the LP relaxation far more than McCormick.
                pairs = valid_pairs[t] | {(tgt, tgt)}
                for k in range(1, max_seg - 1):
                    by_u = defaultdict(list)
                    by_v = defaultdict(list)
                    for (u, v) in pairs:
                        zname = z.get((d_idx, t, k, u, v))
                        if zname is not None:
                            by_u[u].append(zname)
                            by_v[v].append(zname)
                    for u, znames in by_u.items():
                        add(znames + [x[(d_idx, t, k, u)]],
                            [1.0] * len(znames) + [-1.0], 'E', 0.0)
                    for v, znames in by_v.items():
                        add(znames + [x[(d_idx, t, k + 1, v)]],
                            [1.0] * len(znames) + [-1.0], 'E', 0.0)

        # 4. Load / capacity: for each arc and timestep
        for link in net.links:
            arc = (link.from_node, link.to_node)
            cap = link.capacity
            for t in range(num_t):
                fracs_t = flow_fractions_by_time.get(t, {})
                ind = ["u_max"]
                coef = [-cap]
                for d_idx, demand in enumerate(tm.demands):
                    src = demand.source
                    tgt = demand.target
                    vol = tm.get_demand_traffic(d_idx, t)
                    if vol == 0.0:
                        continue

                    # Segment 0 (source -> waypoint 1): linear in x[d,t,1,v]
                    for v in nodes:
                        r = fracs_t.get((src, v), {}).get(arc, 0.0)
                        if abs(r) > 1e-15:
                            ind.append(x[(d_idx, t, 1, v)])
                            coef.append(vol * r)

                    # Middle segments k=1..max_seg-2: linear in z[d,t,k,u,v]
                    pairs = valid_pairs[t] | {(tgt, tgt)}
                    for k in range(1, max_seg - 1):
                        for (u, v) in pairs:
                            r = fracs_t.get((u, v), {}).get(arc, 0.0)
                            if abs(r) > 1e-15:
                                zname = z.get((d_idx, t, k, u, v))
                                if zname:
                                    ind.append(zname)
                                    coef.append(vol * r)

                    # Last segment (waypoint max_seg-1 -> target): linear in x[d,t,max_seg-1,u]
                    for u in nodes:
                        r = fracs_t.get((u, tgt), {}).get(arc, 0.0)
                        if abs(r) > 1e-15:
                            ind.append(x[(d_idx, t, max_seg - 1, u)])
                            coef.append(vol * r)

                if len(ind) > 1:
                    add(ind, coef, 'L', 0.0)

        # 5. Budget constraint
        if budget_active:
            kappa = scen.get_budget(1)
            budget_ind = []
            budget_coef = []

            for d_idx, demand in enumerate(tm.demands):
                tgt = demand.target

                # alpha1: |x[d,0,1,v] - x[d,1,1,v]|  for every v
                for v in nodes:
                    aname = alpha1[(d_idx, v)]
                    x0 = x[(d_idx, 0, 1, v)]
                    x1 = x[(d_idx, 1, 1, v)]
                    # alpha1 >= x0 - x1
                    add([aname, x0, x1], [1.0, -1.0, 1.0], 'G', 0.0)
                    # alpha1 >= x1 - x0
                    add([aname, x1, x0], [1.0, -1.0, 1.0], 'G', 0.0)
                    budget_ind.append(aname)
                    budget_coef.append(1.0)

                # alpha_L: |x[d,0,max_seg-1,u] - x[d,1,max_seg-1,u]| for u != target
                for u in nodes:
                    if u == tgt:
                        continue
                    aname = alpha_L[(d_idx, u)]
                    x0 = x[(d_idx, 0, max_seg - 1, u)]
                    x1 = x[(d_idx, 1, max_seg - 1, u)]
                    add([aname, x0, x1], [1.0, -1.0, 1.0], 'G', 0.0)
                    add([aname, x1, x0], [1.0, -1.0, 1.0], 'G', 0.0)
                    budget_ind.append(aname)
                    budget_coef.append(1.0)

                # gamma: |z[d,0,k,u,v] - z[d,1,k,u,v]| for non-null pairs
                all_pairs_d = set()
                for t in range(num_t):
                    all_pairs_d |= valid_pairs[t]
                for k in range(1, max_seg - 1):
                    for (u, v) in all_pairs_d:
                        gname = gamma.get((d_idx, k, u, v))
                        if gname is None:
                            continue
                        z0name = z.get((d_idx, 0, k, u, v))
                        z1name = z.get((d_idx, 1, k, u, v))
                        if z0name is None and z1name is None:
                            continue
                        # If z variable absent for a timestep, treat as 0 (pair infeasible)
                        g_ind = [gname]
                        if z0name:
                            g_ind.append(z0name)
                        if z1name:
                            g_ind.append(z1name)

                        # gamma >= z0 - z1
                        coef_pos = [1.0] + ([-1.0] if z0name else []) + ([1.0] if z1name else [])
                        add(g_ind, coef_pos, 'G', 0.0)
                        # gamma >= z1 - z0
                        coef_neg = [1.0] + ([1.0] if z0name else []) + ([-1.0] if z1name else [])
                        add(g_ind, coef_neg, 'G', 0.0)

                        budget_ind.append(gname)
                        budget_coef.append(1.0)

            # Sum of all budget auxiliary variables <= kappa
            add(budget_ind, budget_coef, 'L', float(kappa))

        _t_con_add_start = time.perf_counter()
        cpx.linear_constraints.add(
            lin_expr=lhs_list,
            senses=senses_list,
            rhs=rhs_list
        )

        # ------------------------------------------------------------------ #
        # Objective                                                            #
        # ------------------------------------------------------------------ #
        _t_obj_start = time.perf_counter()
        cpx.objective.set_sense(cpx.objective.sense.minimize)
        cpx.objective.set_linear([("u_max", 1.0)])

        # ------------------------------------------------------------------ #
        # MIP warm start: direct routing (all waypoints = target).            #
        # Gives CPLEX a feasible upper bound on u_max from node 0 of B&B.    #
        # ------------------------------------------------------------------ #
        start_vars, start_vals = [], []
        for d_idx, demand in enumerate(tm.demands):
            tgt = demand.target
            for t in range(num_t):
                for k in range(1, max_seg):
                    for v in nodes:
                        start_vars.append(x[(d_idx, t, k, v)])
                        start_vals.append(1.0 if v == tgt else 0.0)
        cpx.MIP_starts.add(SparsePair(ind=start_vars, val=start_vals),
                           cpx.MIP_starts.effort_level.auto)

        _t_solve_start = time.perf_counter()
        cpx.solve()
        _t_solve_end = time.perf_counter()

        # ------------------------------------------------------------------ #
        # Timing report                                                        #
        # ------------------------------------------------------------------ #
        _t_extract_start = time.perf_counter()
        _timings = {
            "var_collect":  _t_var_add_start   - _t_var_collect_start,
            "var_add":      _t_sos_start        - _t_var_add_start,
            "sos_add":      _t_con_collect_start - _t_sos_start,
            "con_collect":  _t_con_add_start    - _t_con_collect_start,
            "con_add":      _t_obj_start        - _t_con_add_start,
            "obj_warmstart":_t_solve_start      - _t_obj_start,
            "cpx_solve":    _t_solve_end        - _t_solve_start,
        }
        _total_build = _t_solve_start - _t0
        _total_all   = _t_solve_end   - _t0
        print("\n=== CPLEX build/solve timing ===")
        for _phase, _sec in _timings.items():
            print(f"  {_phase:<18s} {_sec:7.3f}s  ({100*_sec/_total_all:5.1f}%)")
        print(f"  {'--- build total':<18s} {_total_build:7.3f}s  ({100*_total_build/_total_all:5.1f}%)")
        print(f"  {'--- TOTAL':<18s} {_total_all:7.3f}s")
        print("================================\n")

        # ------------------------------------------------------------------ #
        # Solution extraction                                                  #
        # ------------------------------------------------------------------ #
        sol = cpx.solution
        # CPLEX status codes: 1=optimal, 101/102/103=MIP optimal/feasible
        feasible_statuses = {1, 4, 101, 102, 103}
        if sol.get_status() not in feasible_statuses:
            return {}

        segment_paths = {}
        for d_idx, demand in enumerate(tm.demands):
            src = demand.source
            tgt = demand.target
            for t in range(num_t):
                waypoints = [src]
                for k in range(1, max_seg):
                    best_v, best_val = tgt, -1.0
                    for v in nodes:
                        val = sol.get_values(x[(d_idx, t, k, v)])
                        if val > best_val:
                            best_val, best_v = val, v
                    waypoints.append(best_v)
                # Trim trailing target repetitions, keeping at least [src, tgt]
                while len(waypoints) > 2 and waypoints[-2] == tgt:
                    waypoints.pop()
                # Ensure last element is the target
                if waypoints[-1] != tgt:
                    waypoints.append(tgt)
                segment_paths[(d_idx, t)] = waypoints

        return segment_paths
