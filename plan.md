# ROADEF 2026 Challenge: Optimizer Workflow

## Problem Summary

Given a directed network with capacity constraints, route a set of traffic demands (source → target) across multiple time slots using Segment Routing paths. The goal is to minimize maximum link utilization (MLU), subject to:

- **Max segments**: each path may use at most `max_segments` waypoints
- **Budget**: limits routing changes between consecutive time slots
- **Interventions**: certain links fail at specific time slots

---

## Pipeline Overview

```
setA/{instance}-net.json
setA/{instance}-tm.json        →  Phase 1: Parse  →  Phase 2: ECMP  →  Phase 3: Solve  →  Phase 4: Format  →  Phase 5: Check
setA/{instance}-scenario.json
```

`main.py` orchestrates all phases for each of the 20 instances in `setA/`.

---

## Phase 1 — Data Parsing (`data_parser.py`)

Loads and validates three JSON input files per instance:

| File | Contents | Key classes |
|------|----------|-------------|
| `*-net.json` | Directed graph (nodes, links with capacity & IGP metric) | `Network`, `Link` |
| `*-tm.json` | Traffic demands per time slot | `TrafficMatrix`, `Demand` |
| `*-scenario.json` | `max_segments`, per-timestep budget, link failure interventions | `Scenario`, `BudgetEntry`, `Intervention` |

Validation checks: no duplicate node IDs, all link endpoints exist, all demand endpoints are valid nodes.

---

## Phase 2 — ECMP Flow Fractions (`path_enum.py`)

Precomputes how traffic naturally splits across the network under **Equal-Cost Multi-Path (ECMP)** shortest-path forwarding.

**Output**: `flow_fractions_by_time[t][(s, t_node)][(u, v)]` — the fraction of a unit flow from `s` to `t_node` that passes through edge `(u, v)` at time slot `t`.

**Steps**:
1. Run all-pairs Dijkstra on the base graph (forward + reverse adjacency).
2. For each time slot, apply blocked links from `scenario.interventions` and recompute distances if needed.
3. Build the forwarding DAG for each `(s, t)` pair — edges where `dist[s][u] + w(u,v) + dist[v][t] == dist[s][t]`.
4. Propagate unit flow through the DAG in topological order, splitting equally at each node (ECMP rule).

These fractions are the `r(s, t, (u,v), timestep)` coefficients used in the solver's load constraints.

---

## Phase 3 — CPLEX MIP Solver (`solver.py`)

Formulates and solves a **Mixed-Integer Program** to find optimal waypoint sequences for every demand at every time slot.

### Decision Variables

| Variable | Type | Meaning |
|----------|------|---------|
| `x[d,t,k,v]` | Binary | Position `k` in demand `d`'s path at time `t` is vertex `v` |
| `z[d,t,k,u,v]` | Binary | Linearizes `x[d,t,k,u] * x[d,t,k+1,v]` for middle segments |
| `u_max` | Continuous | Maximum link utilization across all links and time slots |

Boundary positions (0 = source, `max_seg` = target) are fixed, not variables.

`x[d,t,k,*]` is declared as an **SOS1 set** for each `(d, t, k)`, letting CPLEX branch by selecting which element is 1 rather than rounding each binary independently.

### Constraints

1. **Waypoint uniqueness**: exactly one vertex per position per demand per time slot.
2. **Monotone target**: once a position is assigned the target, all later positions are too (encodes paths shorter than `max_segments`).
3. **z marginal constraints**: `z[d,t,k,u,v]` is linked to `x` via transportation-polytope (marginal) equalities rather than McCormick triplets:
   - `sum_v z[d,t,k,u,v] = x[d,t,k,u]` for each `u` (row marginals)
   - `sum_u z[d,t,k,u,v] = x[d,t,k+1,v]` for each `v` (column marginals)

   Since each `x[d,t,k,*]` is one-hot, `z` is a rank-1 outer product and these 2N constraints per `(d,t,k)` give the exact convex hull — tighter than McCormick's 3(P+1) constraints where P ≈ N(N-1).
4. **Load / capacity**: for each link and time slot, the weighted sum of ECMP fractions (from Phase 2) across all demands must not exceed `u_max * capacity`.
5. **Budget**: the total number of segment position changes between time slot 0 and 1 is bounded by `scenario.budget`. Linearized with auxiliary continuous variables `alpha` and `gamma`.

### Objective

Minimize `u_max` (the maximum link utilization).

### Fallback

If CPLEX is unavailable or fails, each demand is routed directly source → target (no waypoints) for all time slots.

---

## Phase 4 — Solution Formatting (`solution_formatter.py`)

Converts the solver's waypoint sequences into the required `srpaths.json` format.

**Input**: `segment_paths[(d_idx, t)]` = `[source, w1, ..., target]`

**Output**:
```json
{
  "srpaths": [
    {"d": 0, "t": 0, "w": [node_a, node_b, node_c]},
    {"d": 0, "t": 1, "w": [...]}
  ]
}
```

Trailing repetitions of the target are trimmed before serialization. The solution is saved to `solutions/{instance}-solution.json`.

---

## Phase 5 — Checker Validation (`checker_runner.py`)

Runs the official checker binary against the generated solution:

```
checker/src/checker-v1.0.0-x86-64_linux \
  --net <net.json> --tm <tm.json> --scenario <scenario.json> --srpaths <solution.json>
```

The checker returns JSON with:
- **MLU** (Maximum Link Utilization)
- **Inventory Load Cost**
- **Jain's Index** (fairness metric)
- Per-timestep objectives and link saturation

Results are saved to `solutions/{instance}-checker.json` and aggregated in `results_summary.json`.

---

## File Structure

```
challenge-roadef-2026/
├── main.py                  # Orchestrates all phases for 20 instances
├── data_parser.py           # Phase 1: parse net/tm/scenario JSON
├── path_enum.py             # Phase 2: ECMP flow fractions
├── solver.py                # Phase 3: CPLEX MIP formulation
├── solution_formatter.py    # Phase 4: srpaths JSON output
├── checker_runner.py        # Phase 5: checker execution & reporting
├── setA/                    # 20 input instances (net, tm, scenario JSON)
├── solutions/               # Generated solution & checker output files
└── results_summary.json     # Aggregated results across all instances
```

---

## Running

```bash
python main.py
```

Requires CPLEX Python API (`import cplex`). Without it, the solver falls back to direct (no-waypoint) routing.
