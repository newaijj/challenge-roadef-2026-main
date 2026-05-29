# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
"""
Cython-accelerated model-building routines for solver.py.

All four functions replace the hot Python loops that construct the CPLEX
variable list and constraint list.

Index dicts (x_col, z_col, etc.) store variable NAME STRINGS as values —
identical to the pure-Python fallback — so every CPLEX API call (SparsePair,
SOS.add, MIP_starts.add, solution.get_values) receives the types it expects.
The speedup comes entirely from Cython eliminating CPython loop overhead and
reducing GC pressure from temporary objects.
"""

from collections import defaultdict


# ---------------------------------------------------------------------------
# 1. build_vars
# ---------------------------------------------------------------------------

def build_vars(
    list demands,
    list wp_lists,          # wp_lists[d_idx] = list of valid node strings
    list wp_sets,           # wp_sets[d_idx]  = set  of valid node strings
    dict valid_pairs_by_t,  # t -> set of (u_str, v_str) ECMP pairs
    int  num_t,
    int  max_seg,
    bint budget_active,
):
    """
    Build the flat variable lists consumed by cplex.variables.add(), plus
    index dicts mapping logical keys -> variable name strings.

    Returns
    -------
    var_names  : list[str]
    var_types  : list[str]   ('B' or 'C')
    var_lb     : list[float]
    var_ub     : list[float]
    x_col      : dict  (d_idx, t, k, v_str) -> name_str
    z_col      : dict  (d_idx, t, k, u_str, v_str) -> name_str
    alpha1_col : dict  (d_idx, v_str) -> name_str   [empty if not budget_active]
    alphaL_col : dict  (d_idx, u_str) -> name_str   [empty if not budget_active]
    gamma_col  : dict  (d_idx, k, u_str, v_str) -> name_str  [empty if not budget_active]
    """
    cdef int d_idx, t, k

    var_names = []
    var_types = []
    var_lb    = []
    var_ub    = []

    x_col      = {}
    z_col      = {}
    alpha1_col = {}
    alphaL_col = {}
    gamma_col  = {}

    # --- x[d,t,k,v]  binary, k in 1..max_seg-1 ---
    for d_idx in range(len(demands)):
        wp = wp_lists[d_idx]
        for t in range(num_t):
            for k in range(1, max_seg):
                for v in wp:
                    name = f"x_{d_idx}_{t}_{k}_{v}"
                    x_col[(d_idx, t, k, v)] = name
                    var_names.append(name)
                    var_types.append('B')
                    var_lb.append(0.0)
                    var_ub.append(1.0)

    # --- z[d,t,k,u,v]  continuous [0,1], k in 1..max_seg-2 ---
    for d_idx in range(len(demands)):
        demand = demands[d_idx]
        tgt    = demand.target
        wp_set = wp_sets[d_idx]
        for t in range(num_t):
            pairs = valid_pairs_by_t[t] | {(tgt, tgt)}
            for k in range(1, max_seg - 1):
                for (u, v) in pairs:
                    if u not in wp_set or v not in wp_set:
                        continue
                    name = f"z_{d_idx}_{t}_{k}_{u}_{v}"
                    z_col[(d_idx, t, k, u, v)] = name
                    var_names.append(name)
                    var_types.append('C')
                    var_lb.append(0.0)
                    var_ub.append(1.0)

    # --- budget auxiliary variables ---
    if budget_active:
        all_pairs_per_demand = []
        for d_idx in range(len(demands)):
            ap = set()
            for t in range(num_t):
                ap |= valid_pairs_by_t[t]
            all_pairs_per_demand.append(ap)

        for d_idx in range(len(demands)):
            demand  = demands[d_idx]
            tgt     = demand.target
            wp      = wp_lists[d_idx]
            wp_set  = wp_sets[d_idx]

            # alpha1[d,v]
            for v in wp:
                name = f"a1_{d_idx}_{v}"
                alpha1_col[(d_idx, v)] = name
                var_names.append(name)
                var_types.append('C')
                var_lb.append(0.0)
                var_ub.append(1.0)

            # alphaL[d,u]  u != tgt
            for u in wp:
                if u == tgt:
                    continue
                name = f"aL_{d_idx}_{u}"
                alphaL_col[(d_idx, u)] = name
                var_names.append(name)
                var_types.append('C')
                var_lb.append(0.0)
                var_ub.append(1.0)

            # gamma[d,k,u,v]
            for k in range(1, max_seg - 1):
                for (u, v) in all_pairs_per_demand[d_idx]:
                    if u not in wp_set or v not in wp_set:
                        continue
                    name = f"g_{d_idx}_{k}_{u}_{v}"
                    gamma_col[(d_idx, k, u, v)] = name
                    var_names.append(name)
                    var_types.append('C')
                    var_lb.append(0.0)
                    var_ub.append(1.0)

    return (var_names, var_types, var_lb, var_ub,
            x_col, z_col, alpha1_col, alphaL_col, gamma_col)


# ---------------------------------------------------------------------------
# 2. build_sos_data
# ---------------------------------------------------------------------------

def build_sos_data(
    list demands,
    list wp_lists,
    dict x_col,
    int  num_t,
    int  max_seg,
):
    """
    Return a list of (ind, weights) tuples — one per SOS1 set — ready for
    a single bulk cpx.SOS.add() call.

    ind     : list[str]   variable names for x[d,t,k,*]
    weights : list[float] 1.0, 2.0, ...
    """
    cdef int d_idx, t, k

    sos_data = []
    for d_idx in range(len(demands)):
        wp = wp_lists[d_idx]
        n  = len(wp)
        weights = [float(i + 1) for i in range(n)]
        for t in range(num_t):
            for k in range(1, max_seg):
                ind = [x_col[(d_idx, t, k, v)] for v in wp]
                sos_data.append((ind, weights))
    return sos_data


# ---------------------------------------------------------------------------
# 3. build_constraints  (uniqueness + monotone + marginals)
# ---------------------------------------------------------------------------

def build_constraints(
    list demands,
    list wp_lists,
    list wp_sets,
    dict valid_pairs_by_t,
    dict x_col,
    dict z_col,
    int  num_t,
    int  max_seg,
):
    """
    Build uniqueness, monotone, and marginal (transportation-polytope)
    constraints.  Returns (ind_lists, coef_lists, senses, rhs) — plain Python
    lists of lists; no SparsePair construction here.
    """
    cdef int d_idx, t, k

    ind_lists  = []
    coef_lists = []
    senses     = []
    rhs_vals   = []

    for d_idx in range(len(demands)):
        demand = demands[d_idx]
        tgt    = demand.target
        wp     = wp_lists[d_idx]

        for t in range(num_t):
            # 1. Uniqueness: sum_v x[d,t,k,v] = 1
            for k in range(1, max_seg):
                ind  = [x_col[(d_idx, t, k, v)] for v in wp]
                coef = [1.0] * len(ind)
                ind_lists.append(ind);   coef_lists.append(coef)
                senses.append('E');      rhs_vals.append(1.0)

            # 2. Monotone: x[d,t,k+1,tgt] - x[d,t,k,tgt] >= 0
            for k in range(1, max_seg - 1):
                ind_lists.append([x_col[(d_idx, t, k + 1, tgt)],
                                   x_col[(d_idx, t, k,     tgt)]])
                coef_lists.append([1.0, -1.0])
                senses.append('G');  rhs_vals.append(0.0)

            # 3. Marginal constraints for z
            pairs = valid_pairs_by_t[t] | {(tgt, tgt)}
            for k in range(1, max_seg - 1):
                by_u = defaultdict(list)
                by_v = defaultdict(list)
                for (u, v) in pairs:
                    zname = z_col.get((d_idx, t, k, u, v))
                    if zname is not None:
                        by_u[u].append(zname)
                        by_v[v].append(zname)

                for u, znames in by_u.items():
                    xname = x_col[(d_idx, t, k, u)]
                    ind_lists.append(znames + [xname])
                    coef_lists.append([1.0] * len(znames) + [-1.0])
                    senses.append('E');  rhs_vals.append(0.0)

                for v, znames in by_v.items():
                    xname = x_col[(d_idx, t, k + 1, v)]
                    ind_lists.append(znames + [xname])
                    coef_lists.append([1.0] * len(znames) + [-1.0])
                    senses.append('E');  rhs_vals.append(0.0)

    return ind_lists, coef_lists, senses, rhs_vals


# ---------------------------------------------------------------------------
# 4. build_load_constraints
# ---------------------------------------------------------------------------

def build_load_constraints(
    list demands,
    list wp_lists,
    dict x_col,
    dict z_col,
    dict arc_index,      # t -> arc(u_str,v_str) -> {(u_str,v_str): frac}
    object traffic,      # TrafficMatrix
    list links,          # net.links
    int  num_t,
    int  max_seg,
    str  umax_name,      # variable name string for u_max ("u_max")
):
    """
    Build arc-capacity / load constraints.
    Returns (ind_lists, coef_lists, senses, rhs_vals).
    """
    cdef int d_idx, t, k
    cdef double vol, frac, cap

    ind_lists  = []
    coef_lists = []
    senses     = []
    rhs_vals   = []

    for link in links:
        arc = (link.from_node, link.to_node)
        cap = link.capacity
        for t in range(num_t):
            pairs_on_arc = arc_index[t].get(arc, {})
            if not pairs_on_arc:
                continue

            ind  = [umax_name]
            coef = [-cap]

            for d_idx in range(len(demands)):
                demand = demands[d_idx]
                src = demand.source
                tgt = demand.target
                vol = traffic.get_demand_traffic(d_idx, t)
                if vol == 0.0:
                    continue

                wp = wp_lists[d_idx]

                # Segment 0: (src, v) pairs
                for v in wp:
                    frac = pairs_on_arc.get((src, v), 0.0)
                    if frac > 1e-15:
                        ind.append(x_col[(d_idx, t, 1, v)])
                        coef.append(vol * frac)

                # Middle segments k=1..max_seg-2
                for k in range(1, max_seg - 1):
                    for (u, v), frac in pairs_on_arc.items():
                        zname = z_col.get((d_idx, t, k, u, v))
                        if zname is not None:
                            ind.append(zname)
                            coef.append(vol * frac)

                # Last segment: (u, tgt) pairs
                for u in wp:
                    frac = pairs_on_arc.get((u, tgt), 0.0)
                    if frac > 1e-15:
                        ind.append(x_col[(d_idx, t, max_seg - 1, u)])
                        coef.append(vol * frac)

            if len(ind) > 1:
                ind_lists.append(ind)
                coef_lists.append(coef)
                senses.append('L')
                rhs_vals.append(0.0)

    return ind_lists, coef_lists, senses, rhs_vals
