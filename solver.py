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

try:
    from solver_build import (
        build_vars,
        build_sos_data,
        build_constraints,
        build_load_constraints,
    )
    HAS_CYTHON = True
except ImportError:
    HAS_CYTHON = False

_BIN = 'B'
_CON = 'C'

class CPLEXSolver:
    def __init__(self, network, traffic_matrix, scenario, time_limit: int = 60,
                 max_segments: int = None):
        self.network = network
        self.traffic = traffic_matrix
        self.scenario = scenario
        self.time_limit = time_limit
        self.max_segments = max_segments

    def build_and_solve(self, flow_fractions_by_time, _shortest_dist=None,
                        waypoint_sets=None):
        """Build and solve the waypoint MIP.

        Args:
            flow_fractions_by_time: dict t -> dict[(s,t_node)] -> dict[(u,v)->float]
                ECMP split coefficients r(s,t_node,(u,v),t) from path_enum.py
            _shortest_dist: dict[(s,t_node)] -> float  (unused, kept for API compat)
            waypoint_sets: optional dict  d_idx -> frozenset of valid waypoint nodes.
                When supplied, x/z variables are only created for nodes in the set,
                reducing the MIP size. Source and target are always valid regardless.
                Pass None (default) to allow all nodes for every demand.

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
        max_seg = scen.max_segments if self.max_segments is None else self.max_segments
        nodes = net.nodes
        num_t = tm.num_time_slots

        _t0 = time.perf_counter()

        # Helper: return ordered valid waypoint nodes for demand d_idx.
        # Always falls back to all nodes when waypoint_sets is None or d_idx absent.
        _all_nodes = nodes  # alias for clarity
        def _wp(d_idx):
            if waypoint_sets:
                ws = waypoint_sets.get(d_idx)
                if ws is not None:
                    # Preserve original node ordering for determinism
                    return [v for v in _all_nodes if v in ws]
            return _all_nodes

        cpx = cplex.Cplex()
        cpx.set_results_stream(None)
        cpx.set_log_stream(None)
        cpx.parameters.timelimit.set(self.time_limit)

        # Accept solutions within 1% of optimal (tight enough for MLU minimisation)
        cpx.parameters.mip.tolerances.mipgap.set(0.01)
        # Emphasise finding feasible solutions fast over proving optimality
        cpx.parameters.emphasis.mip.set(1)
        # Aggressive MIR cuts (very effective for 0-1 polytopes with equality rows)
        cpx.parameters.mip.cuts.mircut.set(2)
        # Gomory fractional cuts (effective with the many equality constraints)
        cpx.parameters.mip.cuts.gomory.set(2)
        # Polish the incumbent solution once the gap falls below 5%
        cpx.parameters.mip.polishafter.mipgap.set(0.05)
        # Symmetry detection: demands with identical (src,tgt) have symmetric x blocks
        cpx.parameters.preprocessing.symmetry.set(5)
        # Aggressive probing: fix variables by logical implication before B&B
        cpx.parameters.mip.strategy.probe.set(3)
        # Node file: spill B&B tree to compressed disk file beyond 4 GB RAM
        cpx.parameters.workmem.set(4096)
        cpx.parameters.mip.strategy.file.set(2)

        # ------------------------------------------------------------------ #
        # Pre-compute helpers shared by both build paths                      #
        # ------------------------------------------------------------------ #
        # Cache wp lists/sets once — used by var build, SOS, constraints,
        # load constraints, and solution extraction.
        wp_lists = [_wp(d_idx) for d_idx in range(len(tm.demands))]
        wp_sets  = [set(w) for w in wp_lists]

        # ------------------------------------------------------------------ #
        # Pre-compute valid (u,v) ECMP pairs per timestep                     #
        # ------------------------------------------------------------------ #
        valid_pairs = {t: set(flow_fractions_by_time.get(t, {}).keys())
                       for t in range(num_t)}

        # ------------------------------------------------------------------ #
        # Inverted arc index: arc_index[t][arc] = {(u,v): fraction}          #
        # Allows the load constraint loop to iterate only over pairs that     #
        # actually route through each arc (O(nnz) instead of O(N^2*L)).      #
        # ------------------------------------------------------------------ #
        arc_index = {}
        for t in range(num_t):
            arc_index[t] = defaultdict(dict)
            for (u, v), arc_fracs in flow_fractions_by_time.get(t, {}).items():
                for arc, frac in arc_fracs.items():
                    arc_index[t][arc][(u, v)] = frac

        # ------------------------------------------------------------------ #
        # Collect all variable names before adding them to CPLEX              #
        # ------------------------------------------------------------------ #
        _t_var_collect_start = time.perf_counter()

        budget_active = (num_t > 1 and scen.get_budget(1) is not None)

        if HAS_CYTHON:
            (var_names, var_types, var_lb, var_ub,
             x_col, z_col,
             _alpha1_col, _alphaL_col, _gamma_col) = build_vars(
                tm.demands, wp_lists, wp_sets,
                valid_pairs, num_t, max_seg, budget_active,
            )
            # x / z / alpha / gamma dicts now map keys -> int column index.
            # The budget constraint block below uses _alpha1_col etc. via
            # column-index paths; we alias to the original names for minimal
            # diff in that block.
            x       = x_col
            z       = z_col
            alpha1  = _alpha1_col
            alpha_L = _alphaL_col
            gamma   = _gamma_col
        else:
            var_names, var_types, var_lb, var_ub = [], [], [], []

            # x[d,t,k,v]  for k in 1..max_seg-1
            x = {}  # (d,t,k,v) -> name
            for d_idx, demand in enumerate(tm.demands):
                wp = wp_lists[d_idx]
                for t in range(num_t):
                    for k in range(1, max_seg):
                        for v in wp:
                            name = f"x_{d_idx}_{t}_{k}_{v}"
                            x[(d_idx, t, k, v)] = name
                            var_names.append(name); var_types.append(_BIN)
                            var_lb.append(0.0); var_ub.append(1.0)

            # z[d,t,k,u,v]  for k in 1..max_seg-2
            z = {}  # (d,t,k,u,v) -> name
            for d_idx, demand in enumerate(tm.demands):
                tgt = demand.target
                wp_set = wp_sets[d_idx]
                for t in range(num_t):
                    pairs = valid_pairs[t] | {(tgt, tgt)}
                    for k in range(1, max_seg - 1):
                        for (u, v) in pairs:
                            if u not in wp_set or v not in wp_set:
                                continue
                            name = f"z_{d_idx}_{t}_{k}_{u}_{v}"
                            z[(d_idx, t, k, u, v)] = name
                            var_names.append(name); var_types.append(_CON)
                            var_lb.append(0.0); var_ub.append(1.0)

            # Budget auxiliary variables
            alpha1 = {}
            alpha_L = {}
            gamma = {}

            if budget_active:
                for d_idx, demand in enumerate(tm.demands):
                    tgt = demand.target
                    wp = wp_lists[d_idx]
                    wp_set = wp_sets[d_idx]
                    for v in wp:
                        name = f"a1_{d_idx}_{v}"
                        alpha1[(d_idx, v)] = name
                        var_names.append(name); var_types.append(_CON)
                        var_lb.append(0.0); var_ub.append(1.0)
                    for u in wp:
                        if u == tgt:
                            continue
                        name = f"aL_{d_idx}_{u}"
                        alpha_L[(d_idx, u)] = name
                        var_names.append(name); var_types.append(_CON)
                        var_lb.append(0.0); var_ub.append(1.0)
                    all_pairs_d = set()
                    for t in range(num_t):
                        all_pairs_d |= valid_pairs[t]
                    for k in range(1, max_seg - 1):
                        for (u, v) in all_pairs_d:
                            if u not in wp_set or v not in wp_set:
                                continue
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

        # Lower bound on u_max: total traffic / total capacity is a network-wide floor.
        total_traffic = sum(tm.get_demand_traffic(d, t)
                            for d in range(len(tm.demands))
                            for t in range(num_t))
        total_capacity = sum(link.capacity for link in net.links)
        if total_capacity > 0:
            lb_umax = total_traffic / (total_capacity * num_t)
            cpx.variables.set_lower_bounds("u_max", lb_umax)

        # SOS1 on x[d,t,k,*]: exactly one node per waypoint position.
        # Tells CPLEX to branch by choosing which element is 1, not by rounding each bit.
        if HAS_CYTHON:
            # One bulk SOS.add call instead of D*T*K individual calls.
            sos_data = build_sos_data(tm.demands, wp_lists, x_col, num_t, max_seg)
            for ind, w in sos_data:
                cpx.SOS.add(type="1", SOS=SparsePair(ind=ind, val=w))
        else:
            for d_idx in range(len(tm.demands)):
                wp = wp_lists[d_idx]
                for t in range(num_t):
                    for k in range(1, max_seg):
                        names = [x[(d_idx, t, k, v)] for v in wp]
                        weights = list(range(1, len(names) + 1))
                        cpx.SOS.add(type="1",
                                    SOS=SparsePair(ind=names, val=weights))

        # ------------------------------------------------------------------ #
        # Constraints                                                          #
        # ------------------------------------------------------------------ #
        _t_con_collect_start = time.perf_counter()

        # All paths accumulate into raw ind/coef lists (no SparsePair yet).
        # The budget block below appends to these lists via add().
        ind_lists  = []
        coef_lists = []
        senses_list = []
        rhs_list    = []

        def add(ind, coefs, sense, rhs):
            ind_lists.append(ind)
            coef_lists.append(coefs)
            senses_list.append(sense)
            rhs_list.append(rhs)

        if HAS_CYTHON:
            # Constraints 1-3: uniqueness, monotone, marginals.
            _ci, _cc, _cs, _cr = build_constraints(
                tm.demands, wp_lists, wp_sets,
                valid_pairs, x_col, z_col, num_t, max_seg,
            )
            ind_lists.extend(_ci);   coef_lists.extend(_cc)
            senses_list.extend(_cs); rhs_list.extend(_cr)

            # Constraint 4: load / capacity.
            # arc_index uses string-keyed arcs (link.from_node, link.to_node) —
            # build_load_constraints accepts the same arc_index structure.
            _li, _lc, _ls, _lr = build_load_constraints(
                tm.demands, wp_lists, x_col, z_col,
                arc_index, tm, net.links, num_t, max_seg, "u_max",
            )
            ind_lists.extend(_li);   coef_lists.extend(_lc)
            senses_list.extend(_ls); rhs_list.extend(_lr)
        else:
            # ---- fallback pure-Python path (constraints 1-3) ----
            for d_idx, demand in enumerate(tm.demands):
                tgt = demand.target
                wp = wp_lists[d_idx]
                for t in range(num_t):
                    # 1. Waypoint uniqueness: sum_v x[d,t,k,v] = 1
                    for k in range(1, max_seg):
                        ind = [x[(d_idx, t, k, v)] for v in wp]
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
                    # Only pairs where both u and v are in wp_set have z variables.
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

            # ---- fallback pure-Python path (constraint 4: load) ----
            # Uses the inverted arc index so only pairs with nonzero ECMP fractions
            # on this arc are visited — O(nnz) instead of O(N^2 * L * D * T).
            for link in net.links:
                arc = (link.from_node, link.to_node)
                cap = link.capacity
                for t in range(num_t):
                    pairs_on_arc = arc_index[t].get(arc, {})  # {(u,v): frac}
                    if not pairs_on_arc:
                        continue

                    ind = ["u_max"]
                    coef = [-cap]

                    for d_idx, demand in enumerate(tm.demands):
                        src = demand.source
                        tgt = demand.target
                        vol = tm.get_demand_traffic(d_idx, t)
                        if vol == 0.0:
                            continue

                        wp = wp_lists[d_idx]

                        # Segment 0: pairs (src, v) — waypoint 1 is v (v must be in wp)
                        for v in wp:
                            frac = pairs_on_arc.get((src, v), 0.0)
                            if frac > 1e-15:
                                ind.append(x[(d_idx, t, 1, v)])
                                coef.append(vol * frac)

                        # Middle segments k=1..max_seg-2: pairs (u,v) in arc_index
                        # z exists only for pairs where both u,v are in wp
                        for k in range(1, max_seg - 1):
                            for (u, v), frac in pairs_on_arc.items():
                                zname = z.get((d_idx, t, k, u, v))
                                if zname:
                                    ind.append(zname)
                                    coef.append(vol * frac)

                        # Last segment: pairs (u, tgt) — waypoint max_seg-1 is u (u must be in wp)
                        for u in wp:
                            frac = pairs_on_arc.get((u, tgt), 0.0)
                            if frac > 1e-15:
                                ind.append(x[(d_idx, t, max_seg - 1, u)])
                                coef.append(vol * frac)

                    if len(ind) > 1:
                        add(ind, coef, 'L', 0.0)

        # 5. Budget constraint — pure Python for both paths (low iteration count).
        if budget_active:
            kappa = scen.get_budget(1)
            budget_ind = []
            budget_coef = []

            for d_idx, demand in enumerate(tm.demands):
                tgt = demand.target
                wp = wp_lists[d_idx]

                # alpha1: |x[d,0,1,v] - x[d,1,1,v]|  for every v in wp
                for v in wp:
                    aname = alpha1[(d_idx, v)]
                    x0 = x[(d_idx, 0, 1, v)]
                    x1 = x[(d_idx, 1, 1, v)]
                    # alpha1 >= x0 - x1
                    add([aname, x0, x1], [1.0, -1.0, 1.0], 'G', 0.0)
                    # alpha1 >= x1 - x0
                    add([aname, x1, x0], [1.0, -1.0, 1.0], 'G', 0.0)
                    budget_ind.append(aname)
                    budget_coef.append(1.0)

                # alpha_L: |x[d,0,max_seg-1,u] - x[d,1,max_seg-1,u]| for u in wp, u != target
                for u in wp:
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
                        if z0name is not None:
                            g_ind.append(z0name)
                        if z1name is not None:
                            g_ind.append(z1name)

                        # gamma >= z0 - z1
                        coef_pos = [1.0] + ([-1.0] if z0name is not None else []) + ([1.0] if z1name is not None else [])
                        add(g_ind, coef_pos, 'G', 0.0)
                        # gamma >= z1 - z0
                        coef_neg = [1.0] + ([1.0] if z0name is not None else []) + ([-1.0] if z1name is not None else [])
                        add(g_ind, coef_neg, 'G', 0.0)

                        budget_ind.append(gname)
                        budget_coef.append(1.0)

            # Sum of all budget auxiliary variables <= kappa
            add(budget_ind, budget_coef, 'L', float(kappa))

        _t_con_add_start = time.perf_counter()
        cpx.linear_constraints.add(
            lin_expr=[SparsePair(ind=i, val=c)
                      for i, c in zip(ind_lists, coef_lists)],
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
            wp = wp_lists[d_idx]
            for t in range(num_t):
                for k in range(1, max_seg):
                    for v in wp:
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
        _cython_tag = " (cython)" if HAS_CYTHON else " (python)"
        _timings = {
            "var_collect" + _cython_tag: _t_var_add_start   - _t_var_collect_start,
            "var_add":                   _t_sos_start        - _t_var_add_start,
            "sos_add" + _cython_tag:     _t_con_collect_start - _t_sos_start,
            "con_collect" + _cython_tag: _t_con_add_start    - _t_con_collect_start,
            "con_add":                   _t_obj_start        - _t_con_add_start,
            "obj_warmstart":             _t_solve_start      - _t_obj_start,
            "cpx_solve":                 _t_solve_end        - _t_solve_start,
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
            src = demand.source  # noqa: F841 (kept for clarity)
            tgt = demand.target
            wp = wp_lists[d_idx]
            for t in range(num_t):
                # Per the problem spec, source and target are NOT waypoints.
                # The segment path ⟨s, w1, ..., wl, t⟩ has l intermediate
                # waypoints and l+1 segments.  With maxSeg segments allowed,
                # at most maxSeg-1 intermediate waypoints fit.
                # We therefore do NOT prepend src here.
                waypoints = []
                for k in range(1, max_seg):
                    best_v, best_val = tgt, -1.0
                    for v in wp:
                        val = sol.get_values(x[(d_idx, t, k, v)])
                        if val > best_val:
                            best_val, best_v = val, v
                    waypoints.append(best_v)
                # Trim trailing target positions: once the MIP encodes a tgt at
                # position k, all subsequent positions are also tgt (monotone
                # constraint).  Strip them — they represent an inactive suffix.
                while waypoints and waypoints[-1] == tgt:
                    waypoints.pop()
                # Remove consecutive duplicate waypoints.  The MIP may assign
                # the same node to two adjacent positions (e.g. when the source
                # equals node 0 and the first variable position is also 0).
                # A duplicate waypoint creates a zero-length segment that adds
                # no routing value and wastes a segment slot.
                deduped = []
                for node in waypoints:
                    if not deduped or deduped[-1] != node:
                        deduped.append(node)
                segment_paths[(d_idx, t)] = deduped

        return segment_paths
