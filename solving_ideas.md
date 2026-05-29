# ROADEF 2026 Challenge — Solving Ideas

## Problem Recap

**T-ASR (T-Adaptive Segment Routing)**: Given an IP/MPLS network with link weights and capacities, route a set of traffic demands using Segment Routing paths (sequences of waypoints) across multiple time periods, where some links fail at certain timesteps. The objective is **lexicographic minimisation** of all link loads across all timesteps (minimise the most loaded link, then the second-most, etc.), subject to:
- Paths must follow shortest-path forwarding (ECMP) between waypoints
- Number of segments ≤ maxSeg (= 6 in all setA instances)
- Budget constraint: number of waypoint changes between consecutive timesteps ≤ κ(t)

## Critical Structural Observations

### All instances have exactly 2 timesteps
- **t = 0**: nominal case — no failures, unconstrained budget (effectively infinite)
- **t = 1**: failure scenario — some links are down, budget κ(1) limits changes from t=0

### Budget is effectively "number of segment edits", not "number of demands changed"
From the distance formula, the minimum cost to reroute one demand is **3** (adding a waypoint to a direct path removes 1 segment and adds 2). This has a big implication:

| Instance | Budget | Effective max demand reroutes |
|----------|--------|-------------------------------|
| 05 | 1 | **0** — no changes possible |
| 10 | 1 | **0** — no changes possible |
| 06 | 13 | ~4 |
| 08 | 13 | ~4 |
| 09 | 18 | ~6 |
| 01 | 51 | ~17 |
| 07 | 90 | ~30 |

**Instances 05 and 10 have budget=1, meaning t=1 routing is identical to t=0 routing.** The only effect at t=1 is that some links are removed from the network, which changes ECMP routing automatically. This means for these instances we need to jointly optimise for both timesteps simultaneously — the t=0 routing must work well under the failure scenario too.

### ECMP split coefficients are pre-computable
The split coefficient r(u, v, a, t) is determined entirely by the network topology at timestep t (which links are up). These can be computed once using all-pairs shortest paths on the modified graph Gt. This pre-computation is O(V³) or O(V·E·log V) per timestep — cheap relative to the optimisation.

### The problem is a multi-commodity flow problem with path structure
Each demand needs to be assigned a segment path ⟨s, w₁, ..., wₗ, t⟩. The actual routing (and hence load) is determined by ECMP on the forwarding graphs. The combinatorial difficulty comes from choosing waypoints.

---

## Approach 1: MIP Formulation (for small/medium instances)

This is the most principled approach and guarantees optimal solutions for instances that can be solved within the time limit.

**Decision variables**: Binary x^{d,t}_{ij} = 1 if demand d at time t uses segment (i,j).

**Key precomputation**: For each ordered pair (u,v) and timestep t, compute r(u,v,a,t) via shortest paths in Gt. This gives a tensor that maps (source, target, arc, timestep) → split fraction.

**Load on arc a at time t**:
```
λ(a,t) = Σ_d Σ_{i,j} r(i,j,a,t) · ν(d,t) · x^{d,t}_{ij}  /  c(a)
```

**Constraints**:
1. Flow conservation on segment graph (ensures valid path from s to t)
2. Segment count ≤ maxSeg per demand per timestep
3. Budget: Σ_{d,i,j} |x^{d,t}_{ij} - x^{d,t-1}_{ij}| ≤ κ(t) (linearised with auxiliary variables)

**Handling the lexicographic objective**: Use the **epsilon-constraint** method iteratively:
1. Minimise λ_max = max_{a,t} λ(a,t). Fix λ_max = λ*_max.
2. Minimise the second-highest load. Fix it. Repeat.

This is exact but slow for many links. A faster practical approximation: instead of full lexicographic minimisation, minimise a **weighted sum** Σ_k exp(k) · λ'(k) where λ'(k) is the k-th largest load. With exponentially increasing weights, this closely approximates lexicographic minimisation. Even simpler: minimise Σ_{a,t} f(λ(a,t)) where f is a convex increasing function (e.g. piecewise linear approximation of x² or exp(x)).

**Tightening the MIP**: Only include variables x^{d,t}_{ij} for segments (i,j) that could plausibly lie on a shortest path between any pair of nodes in Gt. This dramatically reduces the variable count.

**Estimated scale for largest instance (setA-10)**:
- 1000 demands × 2 timesteps × 150 nodes × 150 nodes = 45M variables (too large)
- Pruned by valid-segment filtering: maybe 1000 × 2 × (average ~20 valid segments per demand) = 40K variables — tractable

---

## Approach 2: Column Generation (for medium/large instances)

Instead of enumerating edges, explicitly enumerate segment **paths** and use LP column generation.

**Master LP**: For each (demand d, timestep t), select one path p from the candidate set P^{d,t}:
```
min  λ_max
s.t. Σ_p y^{d,t}_p = 1                          ∀ d, t
     Σ_{d,t,p} ν(d,t) · load(p,a,t) · y^{d,t}_p ≤ λ_max · c(a)   ∀ a, t
     budget constraints (coupling t=0 and t=1)
     y^{d,t}_p ≥ 0
```

where load(p, a, t) = Σ_{(i,j) ∈ p} r(i,j,a,t) is the contribution of path p to arc a's load at time t.

**Pricing problem**: For each demand d and timestep t, find the path p that minimises the reduced cost (most negative). This is a shortest-path problem in a modified graph with edge costs equal to the dual variables (shadow prices) of the capacity constraints. Since paths are sequences of waypoints with ECMP between them, the pricing subproblem is itself a segment-path problem — but because maxSeg is small (≤6), it can be solved by a bounded-depth search.

**Advantage**: Works well because the number of "useful" paths per demand is small in practice, and LP relaxation gives tight bounds. Add integrality constraints at the end and solve as IP.

**Budget constraint complication**: The budget constraint couples t=0 and t=1 paths. This can be handled by:
- Generating path pairs (p₀, p₁) jointly and tracking their distance
- Or using a Lagrangian relaxation of the budget constraint

---

## Approach 3: Two-Stage Greedy Heuristic (fast, works on all instances)

This is the most practical approach for a competition — fast, easy to implement, gives good solutions.

**Stage 1 — Solve t=0 freely**:
1. Compute loads with no waypoints (direct shortest path routing)
2. Repeat until no improvement:
   - Find the most loaded arc (a*, 0)
   - For each demand d contributing significant flow to a*: try all single-waypoint insertions w ∈ V
   - Accept the (d, w) pair that best reduces max load (greedy best improvement)
3. Stop when max load stops improving or a time budget is reached

**Stage 2 — Solve t=1 with budget**:
1. Start from t=0 solution as the base
2. Identify demands whose paths degrade significantly at t=1 (due to failed links)
3. For demands affected by failures: try re-routing with new waypoints, tracking budget cost
4. Use a greedy approach: pick the rerouting that gives the best improvement per budget unit spent
5. Stop when budget is exhausted or no beneficial changes remain

**Key optimisation for budget=1 instances** (05, 10): Skip Stage 2 entirely, and in Stage 1 also consider the t=1 objective — use a combined objective that penalises high loads at BOTH timesteps.

---

## Approach 4: Local Search / Variable Neighbourhood Search

Start from the greedy solution (or any feasible solution) and apply local moves to improve lexicographically.

**Move types**:
1. **Waypoint insertion**: Add waypoint w to demand d at time t (cost: 3 budget units if changing t=1)
2. **Waypoint removal**: Remove a waypoint from a path (cost: 3 budget units)
3. **Waypoint substitution**: Replace waypoint w₁ with w₂ for demand d (cost: 4 budget units)
4. **Waypoint swap**: Exchange waypoints between two demands (maintains budget if applied to t=1)
5. **Path copy**: Set t=1 path equal to t=0 path (can reduce budget usage, freeing budget for other changes)

**Acceptance criterion**: Accept a move if it improves the lexicographic objective. The lexicographic comparison can be approximated by comparing sorted load vectors.

**Budget tracking**: For t=1 moves, maintain a running count of budget used. Only attempt moves that fit within the remaining budget.

**Neighbourhood search order**: Start with the move type that historically gives the best improvement (adaptive VNS).

---

## Approach 5: Lagrangian Relaxation of Budget Constraint

The budget constraint is the hardest coupling constraint. Relax it with multiplier μ:

```
L(μ) = min_{x} [lex_obj(x) + μ · (Σ changes - κ)]
```

The Lagrangian subproblem decomposes by demand: for each demand d, find the optimal pair of paths (p^{d,0}, p^{d,1}) that minimises its contribution to load + μ · dist(p^{d,0}, p^{d,1}).

The subproblem for each demand is: find segment paths for t=0 and t=1 that minimise load contribution plus a penalty for changes. With maxSeg=6 and typically 20–50 waypoint candidates, this is tractable by enumeration.

Update μ via subgradient: μ ← μ + α · (Σ changes - κ).

**Advantage**: Decomposes the problem into per-demand subproblems that are independently solvable. Very scalable.

**Disadvantage**: Gives a lower bound (dual bound), not a primal solution. Need a rounding/repair step.

---

## Approach 6: Precomputed Candidate Path Library + Set-Packing MIP

**Key insight**: We don't need to consider all possible segment paths — only a small set of "interesting" ones.

For each (demand d, timestep t), precompute:
- The shortest path (0 waypoints)
- k-shortest segment paths with 1 waypoint (try every node as waypoint, rank by resulting load contribution)
- A few 2-waypoint paths on known bottleneck routes

Then solve a MIP over this restricted candidate set — much smaller than the full variable space.

**Candidate path scoring heuristic**: For a candidate path p for demand d at time t, compute its "load footprint" = Σ_a load(p, a, t) · w_a, where w_a is a weight that penalises already-congested links. Rank paths by load footprint and keep the top K (e.g. K=10) per demand.

With K=10 per demand × 1000 demands × 2 timesteps = 20K binary variables in the MIP — very tractable.

---

## Recommended Implementation Strategy

Given the competition context and instance sizes, here's a practical sequence:

### Phase A — Fast baseline (Days 1–2)
Implement the **two-stage greedy heuristic** (Approach 3). This gives a valid, reasonably good solution for all instances quickly. Use this as a benchmark.

### Phase B — MIP for small instances (Days 3–4)
Implement the **MIP formulation** (Approach 1) with CPLEX. Use the greedy solution as a warm start. Focus on instances 01–04 (≤50 nodes, few demands) where exact solution is feasible.

For the lexicographic objective: use the piecewise-linear convex approximation first (fast), then switch to epsilon-constraint for instances where time allows.

### Phase C — Column generation / candidate paths for medium instances (Days 5–7)
Implement **candidate path library** (Approach 6) for instances 05–09. Precompute ~10 candidate paths per demand, solve the reduced MIP.

### Phase D — Local search for large instances (Days 8–10)
Add **local search** (Approach 4) on top of the greedy solution, particularly for instance 10 (1000 demands, budget=1). Since budget=1 means no changes allowed, the full optimisation is a single-timestep joint problem — highly amenable to local search.

### Phase E — Combine and tune
Run CPLEX-based MIP with local-search warm starts. Use checker output to identify which instances have the most room for improvement and focus effort there.

---

## Special Case: Budget=1 Instances (05 and 10)

These deserve special treatment. Since no routing changes are allowed from t=0 to t=1:

- The **t=1 load is fully determined by the t=0 routing** and the network changes
- The combined objective is: lex min over loads at BOTH t=0 and t=1 simultaneously
- This is a **single-period robust routing problem** — find routing that works well in both the nominal network and the failure network

**Approach**: Reformulate as a single MIP that jointly considers both timesteps but shares the same waypoint variables. The two load vectors just use different split coefficients (r(u,v,a,0) vs r(u,v,a,1) where some arcs are removed). This halves the variable count and removes the budget constraint entirely.

---

## Implementation Notes

- **Precompute all split coefficients**: For each timestep t, run Dijkstra from each node in Gt. Mark edges on shortest paths. Compute ECMP fractions. Store as sparse matrix. This is the most critical precomputation.
- **The checker binary** (`checker/src/checker-v1.0.0-x86-64_linux`) should be used to validate every solution before submission.
- **Lexicographic comparison**: Two sorted load vectors L and L' satisfy L <_lex L' iff the first index where they differ has L[i] < L'[i]. In practice, compare max loads first; if equal, compare second max, etc. This can be done with numpy argsort.
- **Budget linearisation**: The absolute value |x - x'| can be linearised as z⁺ + z⁻ where x - x' = z⁺ - z⁻, z⁺,z⁻ ≥ 0.
