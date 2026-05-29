# Plan: CPLEX-based ROADEF 2026 Optimizer with Checker Integration

## Overview

Build a Python script that formulates each ROADEF 2026 challenge instance as a mixed-integer program using CPLEX. The optimization performs lexicographic minimization of link utilization across all time slots (minimize the most congested link, then the 2nd most, etc.). Solutions are saved in the required `srpaths.json` format and validated using the provided checker tool.

## Key Requirements

- **Objective**: Lexicographic minimization of per-link loads across all time slots (as specified on page 5 of the challenge PDF)
- **Time Limit**: 300 seconds per instance
- **Instances**: All 20 instances in setA/
- **Output**: Solutions saved to solutions/ folder as setA-XX-solution.json
- **Validation**: Run checker on each solution and collect results
- **Status**: CPLEX is already installed

## Problem Context

### Input Data Formats
1. **Network (net.json)**: Directed graph with nodes and bidirectional links (capacity, IGP metric)
2. **Traffic Matrix (tm.json)**: Multi-period demands with traffic values for each time slot
3. **Scenario (scenario.json)**: Constraints (max_segments, budget per timestep, link failure interventions)

### Solution Format
Output must be `srpaths.json` with segment routing paths:
```json
{
  "srpaths": [
    {"d": 0, "t": 0, "w": [n1, n2, ...]},
    {"d": 0, "t": 1, "w": [...]}
  ]
}
```
Where `d` = demand index, `t` = time slot, `w` = waypoint sequence

### Checker Tool
The included checker (checker/src/checker-v1.0.0-x86-64_linux) validates solutions and computes:
- Maximum Link Utilization (MLU)
- Inventory Load Cost
- Jain's Index (fairness metric)
- Per-timestep objectives and link saturation

## Solution Architecture

### Phase 1: Data Structures & Parsing *(independent)*

**Deliverable**: `data_parser.py`

1. Define Python classes:
   - `Network`: nodes, links (id, capacity, metric, directionality)
   - `TrafficMatrix`: demands with multi-period traffic vectors
   - `Scenario`: constraints (max_segments, budget arrays, interventions)
   - `Solution`: container for srpaths with validation

2. Implement JSON loaders:
   - `load_network(filename)` → Network object
   - `load_traffic_matrix(filename)` → TrafficMatrix object
   - `load_scenario(filename)` → Scenario object

3. Data validation:
   - Verify no duplicate node IDs
   - Verify all link endpoints exist in graph
   - Verify demand (s, t) pairs are valid nodes
   - Check budget and intervention timesteps are within [0, num_time_slots)

### Phase 2: Shortest Path Graph Construction *(depends on Phase 1)*

**Deliverable**: `path_enum.py`

Precompute all edges that lie on ANY shortest path between each pair of vertices. This allows the CPLEX model to construct valid shortest paths dynamically without explicit path enumeration.

1. **All-pairs shortest distances**:
   - Run Floyd-Warshall or Dijkstra from each node to compute `dist[s][t]` for all (s,t) pairs
   - Time complexity: O(V³) for Floyd-Warshall or O(V * (E log V)) for Dijkstra from each vertex
   - For typical instances (hundreds of nodes), Floyd-Warshall is acceptable

2. **Identify valid shortest-path edges**:
   - For each edge (u,v) with weight w(u,v), mark as valid for pair (s,t) if:
     ```
     dist[s][u] + w(u,v) + dist[v][t] == dist[s][t]
     ```
   - Build data structure mapping each (s,t) pair to set of valid edges on any shortest path

3. **Handle interventions**:
   - For each timestep with blocked links, compute separate shortest-path edge sets
   - Store per-timestep valid edges: `valid_edges[s][t][time_slot]` = {(u,v), (x,y), ...}
   - Blocked links are automatically excluded from shortest paths

4. **Data structure**:
   ```python
   # For each (source, target) pair, store set of edges that appear in some shortest path
   valid_edges = {
       (s, t): set([(u,v), (x,y), ...]),  # undirected or directed based on graph
       ...
   }
   
   # Per-timestep variant (if interventions present):
   valid_edges_by_time = {
       t: {(s, d): set(edges), ...},
       ...
   }
   
   # Also store shortest distances for constraint building
   shortest_dist = {(s, t): distance, ...}
   ```

5. **Validate max_segments constraint on edges**:
   - For each edge (u,v) in valid_edges[(s,t)], verify that any shortest path using it respects max_segments
   - Conservative approach: only include edges (u,v) where both:
     - `dist[s][u] ≤ max_segments` (path from s to u is short enough)
     - `dist[v][t] ≤ max_segments` (path from v to t is short enough)
   - Ensures any shortest path constructed via these edges will satisfy the constraint

### Phase 3: CPLEX Model Formulation *(depends on Phases 1 & 2)*

**Deliverable**: `solver.py`

#### Decision Variables

- `y[d][t][u][v]` ∈ {0,1}: binary variable indicating whether edge (u,v) is used by demand d at timestep t
- `f[v][d][t]` ≥ 0: continuous flow variable for unit demand d arriving at intermediate node v at time t (used for flow conservation)
- `u[i][t]` ≥ 0: continuous variable for link i utilization at timestep t
- `u_max` ≥ 0: auxiliary variable for maximum link utilization (for lexicographic objective)

#### Constraints

1. **Valid edge usage** (only use edges in valid_edges computed in Phase 2):
   ```
   y[d][t][u][v] ∈ valid_edges[s_d][t_d]  ∀ d, t, (u,v)
   ```
   (implemented as: y[d][t][u][v] = 0 if (u,v) ∉ valid_edges[s_d][t_d])

2. **Flow conservation** (ensure path forms from source s_d to target t_d):
   ```
   ∑_{v: (v,u) ∈ E} y[d][t][v][u] + (1 if u == s_d else 0) = ∑_{v: (u,v) ∈ E} y[d][t][u][v] + (1 if u == t_d else 0)
   ∀ u ∈ V, d, t
   ```
   This ensures flow enters and leaves each intermediate node equally, with s_d emitting 1 unit and t_d receiving 1 unit.

3. **Single path enforcement** (exactly one unit of flow):
   ```
   ∑_{v: (s_d, v) ∈ E} y[d][t][s_d][v] = 1  ∀ d, t
   ```
   Demand d at time t uses exactly one outgoing edge from its source.

4. **Max segments constraint** (respect maximum waypoint limit):
   ```
   ∑_{(u,v)} y[d][t][u][v] ≤ max_segments + 1  ∀ d, t
   ```
   (Total edges in path ≤ max_hops; since path length = hops + 1 waypoints, this translates to max_segments + 1 edges)

5. **Link capacity** (per timestep):
   ```
   ∑_d demand[d][t] * y[d][t][u][v] ≤ capacity[u][v]  ∀ (u,v), t
   ```

6. **Budget constraints** (limit routing changes between consecutive timesteps):
   ```
   ∑_d (1 - overlap[d][t][t+1]) ≤ budget[t]  ∀ t ∈ [0, T-2]
   ```
   Where `overlap[d][t][t+1] = 1` if demand d uses the same edges at time t and t+1, else 0.
   
   *Implementation*: Define auxiliary binary `same_path[d][t]` ∈ {0,1} where:
   ```
   same_path[d][t] ≥ y[d][t][u][v] + y[d][t+1][u][v] - 1  ∀ (u,v)
   same_path[d][t] ≤ (1/|E|) * ∑_{(u,v)} y[d][t][u][v] * y[d][t+1][u][v]
   ```
   Then routing changes = ∑_d (1 - same_path[d][t])

7. **Link utilization tracking**:
   ```
   u[i][t] = (∑_d demand[d][t] * y[d][t][u][v]) / capacity[u][v]  ∀ edge i=(u,v), t
   ```

8. **Max utilization bound**:
   ```
   u[i][t] ≤ u_max  ∀ i, t
   ```

#### Objective: Lexicographic Minimization

Implementation using epsilon-constraint method (same as before):

1. **First level**: Minimize u_max (maximum link utilization)
   - Solve: minimize u_max
   - Store optimal value as `u_max_opt`

2. **Second level**: Minimize 2nd-highest utilization
   - Add constraint: u_max = u_max_opt (fix first level)
   - Create new auxiliary variable `u_2max`
   - Solve: minimize u_2max subject to u_max = u_max_opt

3. **Subsequent levels**: Repeat for 3rd, 4th, ... highest utilizations
   - Continue until convergence or time limit

#### CPLEX Configuration
```python
cplex_params = {
    "timelimit": 300,  # 300 seconds per instance
    "emphasis": "optimality",  # or "feasibility" if time-critical
    "mip_tolerance": 1e-4,  # relative MIP gap
    "log_verbosity": 2,  # moderate logging
}
```

### Phase 4: Solution Reconstruction & Format Conversion *(depends on Phases 2 & 3)*

**Deliverable**: `solution_formatter.py`

1. Extract CPLEX solution:
   - For each (d, t) pair, retrieve selected edges where `y[d][t][u][v] = 1`
   - Reconstruct path as waypoint sequence by following selected edges from source s_d to target t_d

2. Path reconstruction algorithm:
   ```python
   def reconstruct_path(demand_d, timestep_t, selected_edges):
       s = demand_d.source
       current = s
       path = [s]
       remaining_edges = set(selected_edges)
       
       while current != demand_d.target and remaining_edges:
           # Find next edge
           next_node = None
           for (u, v) in remaining_edges:
               if u == current:
                   next_node = v
                   remaining_edges.remove((u, v))
                   break
           if next_node is None:
               raise ValueError(f"Path reconstruction failed for demand {demand_d}, time {timestep_t}")
           path.append(next_node)
           current = next_node
       
       return path  # waypoints including source and target
   ```

3. Build srpaths structure:
   ```python
   srpaths = []
   for d, t in all_demand_timesteps:
       selected_edges = [(u,v) for (u,v) in valid_edges if y[d][t][u][v] == 1]
       waypoints = reconstruct_path(demands[d], t, selected_edges)
       srpaths.append({
           "d": d,
           "t": t,
           "w": waypoints
       })
   ```

4. Validate output:
   - Verify all (d, t) pairs are present
   - Check no duplicate (d, t) entries
   - Validate each path: starts at source, ends at target, uses valid edges only
   - Verify path length ≤ max_segments + 1 edges

5. Serialize to JSON:
   ```python
   solution_dict = {"srpaths": srpaths}
   json.dump(solution_dict, open(output_file, 'w'), indent=2)
   ```

### Phase 5: Checker Integration *(independent; can develop in parallel)*

**Deliverable**: `checker_runner.py`

1. Implement checker execution:
   ```python
   def run_checker(net_file, scenario_file, tm_file, solution_file):
       cmd = [
           "./checker/src/checker-v1.0.0-x86-64_linux",
           "-net", net_file,
           "-tm", tm_file,
           "-s", scenario_file,
           "-p", solution_file
       ]
       result = subprocess.run(cmd, capture_output=True, text=True)
       return json.loads(result.stdout)
   ```

2. Parse and format output:
   - Extract per-timestep objectives (MLU, costs, etc.)
   - Identify most saturated links
   - Format using existing `format_checker_output.py`

3. Log results:
   - Instance name, solve status, objective value, checker validation output
   - Flag any checker errors or infeasibilities

### Phase 6: Main Orchestration Script *(depends on all previous phases)*

**Deliverable**: `main.py`

```python
def main():
    instances = [f"setA-{i:02d}" for i in range(1, 21)]
    results = []
    
    for instance_name in instances:
        print(f"\n{'='*60}")
        print(f"Solving {instance_name}...")
        print(f"{'='*60}")
        
        # Phase 1: Parse input data
        net_file = f"setA/{instance_name}-net.json"
        tm_file = f"setA/{instance_name}-tm.json"
        scenario_file = f"setA/{instance_name}-scenario.json"
        
        network = data_parser.load_network(net_file)
        traffic = data_parser.load_traffic_matrix(tm_file)
        scenario = data_parser.load_scenario(scenario_file)
        
        # Phase 2: Compute shortest path edge structure
        valid_edges, shortest_dist = path_enum.compute_valid_edges(
            network, scenario, max_segments=scenario.max_segments
        )
        
        # Phase 3: Build and solve CPLEX model
        solver = CPLEXSolver(network, traffic, scenario, valid_edges, shortest_dist)
        solution = solver.solve()
        
        if solution is None:
            print(f"FAILED to find feasible solution for {instance_name}")
            results.append({
                "instance": instance_name,
                "status": "INFEASIBLE",
                "objective": None,
                "gap": None
            })
            continue
        
        # Phase 4: Format and save solution
        srpaths = solution_formatter.format_solution(solution)
        solution_file = f"solutions/{instance_name}-solution.json"
        solution_formatter.save_srpaths(srpaths, solution_file)
        
        # Phase 5: Run checker
        checker_output = checker_runner.run_checker(
            net_file, scenario_file, tm_file, solution_file
        )
        
        # Log results
        results.append({
            "instance": instance_name,
            "status": "SOLVED",
            "objective": solver.get_objective_value(),
            "gap": solver.get_mip_gap(),
            "checker_output": checker_output
        })
        print(f"✓ {instance_name}: Objective = {solver.get_objective_value():.4f}, Gap = {solver.get_mip_gap():.2f}%")
    
    # Generate summary report
    print_summary_report(results)
    save_results_json(results, "results_summary.json")

if __name__ == "__main__":
    main()
```

### Phase 7: Dependency Management & Testing

**Deliverable**: `requirements.txt` and `test_*.py`

1. Update requirements.txt:
   ```
   docplex>=2.20.0
   networkx>=2.6
   numpy>=1.21
   ```

2. Unit tests:
   - `test_data_parser.py`: Verify JSON loading and validation
   - `test_path_enum.py`: Validate valid-edge computation (Floyd-Warshall + edge filtering)
   - `test_solution_formatter.py`: Check srpaths JSON schema compliance and path reconstruction
   - `test_solver.py`: Mock CPLEX model; verify flow conservation and other constraints are built

3. Integration test:
   - Run on setA-01; verify end-to-end execution
   - Inspect output files and checker results

## File Structure

```
challenge-roadef-2026/
├── solver.py                    # CPLEX model construction & solving
├── data_parser.py               # Load & parse JSON inputs
├── path_enum.py                 # Compute all edges on any shortest path between pairs
├── solution_formatter.py        # Convert CPLEX → srpaths.json
├── checker_runner.py            # Execute checker; parse output
├── main.py                      # Orchestrate all phases
├── requirements.txt             # Dependencies (add docplex, networkx)
├── test_data_parser.py          # Unit tests for parsing
├── test_path_enum.py            # Unit tests for path enumeration
├── test_solution_formatter.py   # Unit tests for format conversion
├── test_solver.py               # Unit tests for CPLEX model
├── results_summary.json         # Output: aggregated results
├── setA/                        # Input instances
├── solutions/                   # Output: generated srpaths.json files
└── checker/                     # Provided checker binary & source

```

## Verification & Testing Strategy

### Level 1: Unit Tests (before integration)
- Parse test JSON files → verify correct data structures
- Compute valid edges on small test graph → verify shortest distances and edge filtering
- Test path reconstruction algorithm → verify waypoint sequences are correct
- Format mock CPLEX solution → verify srpaths.json schema

### Level 2: Single Instance Integration Test
- Run full pipeline on setA-01
- Inspect srpaths.json manually; verify paths are valid
- Run checker; verify no validation errors
- Check objective value is reasonable

### Level 3: Full Run
- Execute all 20 instances sequentially
- Monitor for crashes, timeouts, or errors
- Verify all 20 solutions generated
- Compare objective values across instances

### Level 4: Output Validation
- Spot-check 3-5 random srpaths.json files for schema compliance
- Review checker output: MLU, costs, fairness metrics
- Verify no infeasibilities reported by checker

## Critical Design Decisions & Rationale

| Decision | Choice | Rationale |
|----------|--------|-----------|
| **Path space representation** | All edges on any shortest path (implicit enumeration) | Avoids explosion of explicit path variables; captures all valid shortest-path options within CPLEX model; guarantees optimality within shortest-path solutions |
| **Distance computation** | Floyd-Warshall algorithm | O(V³) precomputation is efficient for typical network sizes (hundreds of nodes); exact all-pairs shortest paths |
| **Lexicographic implementation** | Epsilon-constraint method (iterative solve) | Straightforward to implement; respects prioritization order exactly; fits CPLEX framework |
| **Path change tracking** | Auxiliary binary variable `same_path[d][t]` | Tracks edge overlap between consecutive timesteps; enables tight budget constraint encoding |
| **Infeasibility handling** | Return best feasible solution; flag in report | Graceful degradation; avoids crashes; acceptable for heuristic use |
| **Resume capability** | Log instance status; allow restart from checkpoint | Safety net for long multi-instance runs; aids debugging |

## Assumptions & Constraints

1. **Bidirected links**: Each link in net.json represents one direction; reverse links are implicitly available
2. **Shortest path routing**: All valid solutions must route demands along some shortest path (lexicographic objective naturally drives this)
3. **Demand routability**: Assume no instance has demand that cannot be routed via some shortest path (validated by checker)
4. **Time slot independence**: Demands are independent across timesteps (no flow continuity)
5. **Budget semantics**: Budget[t] limits the *number of demands* that change routing from t to t+1 (not the magnitude of change)
6. **Max segments feasibility**: Max_segments is always ≥ network diameter (else some demands unreachable within constraint)

## Expected Outputs

1. **For each instance**:
   - `solutions/setA-XX-solution.json`: Valid srpaths format
   - Checker output: MLU, costs, metrics
   - Log entry: solve time, gap, status

2. **Aggregate**:
   - `results_summary.json`: Across all 20 instances, aggregated metrics
   - Console output: Progress table, summary statistics
   - Analysis: Which instances were hardest? What was average solve time? Were all provably optimal or heuristic?

## Next Steps After Implementation

1. **Tune CPLEX parameters**: If solve times are consistently hitting time limit, try different emphasis settings, presolve options, or cutting plane strategies
2. **Refine objective**: If lexicographic approach is too slow, switch to weighted single-objective (e.g., `minimize: 10^6 * u_max + 10^4 * u_2max + ...`)
3. **Parallelize**: Solve multiple instances concurrently on multi-core machine
4. **Extend beyond shortest paths**: If optimality gap is poor, consider allowing non-shortest paths (requires new Phase 2 approach)
4. **Tune CPLEX parameters**: Experiment with emphasis, tolerances, presolve settings
5. **Compare against baselines**: Implement simple greedy routing heuristic; compare quality

## Further Refinements (Optional)

- **Column generation**: Replace static path enumeration with dynamic column generation during branch-and-bound
- **Decomposition**: Use Dantzig-Wolfe for time-indexed formulation (may improve bounds)
- **Heuristics**: Implement local search or simulated annealing for quick feasible solutions
- **Warm-starting**: Seed CPLEX with solution from previous instance (if similar structure)
