"""
Phase 5 Orchestration: main.py

Coordinates phases 1, 2 (shortest-edge computation), 3 (solver placeholder), 4 (solution formatting), and 5 (checker run).
This implements the orchestration loop and uses the modules we created.
"""

import os
import sys
import json
from pathlib import Path
from typing import Dict, Any

from data_parser import load_network, load_traffic_matrix, load_scenario, validate_data_consistency
from solution_formatter import build_srpaths_from_edge_selection, save_srpaths
from checker_runner import run_checker, print_summary_report, save_results_json

from path_enum import compute_ecmp_fractions
from solver import CPLEXSolver


def ensure_solutions_dir():
    os.makedirs('solutions', exist_ok=True)


def solve_instance(instance_name: str, checker_path: str) -> Dict[str, Any]:
    net_file = f"setA/{instance_name}-net.json"
    tm_file = f"setA/{instance_name}-tm.json"
    scenario_file = f"setA/{instance_name}-scenario.json"

    # Phase 1: parse
    network = load_network(net_file)
    traffic = load_traffic_matrix(tm_file)
    scenario = load_scenario(scenario_file)
    validate_data_consistency(network, traffic)

    # Phase 2: compute ECMP flow fractions per (s,t) pair at each timestep
    flow_fractions_by_time, shortest_dist = compute_ecmp_fractions(network, scenario)

    # Derive the set of traversed edges per (s,t) pair for the solver
    valid_edges_by_time = {
        tstep: {pair: set(fracs.keys()) for pair, fracs in per_pair.items()}
        for tstep, per_pair in flow_fractions_by_time.items()
    }

    # Phase 3: CPLEX solver
    solver = CPLEXSolver(network, traffic, scenario, time_limit=300)
    try:
        edge_selection = solver.build_and_solve(valid_edges_by_time, shortest_dist)
    except Exception as e:
        print(f"CPLEX solver failed or not available: {e}. Falling back to greedy routing.")
        # Greedy fallback: BFS on per-timestep valid edges to find a shortest-path
        edge_selection = {}
        demands_info = [(d.source, d.target) for d in traffic.demands]
        from collections import deque
        for d_idx, demand in enumerate(traffic.demands):
            s = demand.source
            t = demand.target
            for timestep in range(traffic.num_time_slots):
                per_pair = valid_edges_by_time.get(timestep, {})
                allowed = per_pair.get((s, t), set())
                q = deque()
                q.append((s, [s]))
                used_edges = set()
                found = False
                visited = set([s])
                while q and not found:
                    node, path = q.popleft()
                    if node == t:
                        for i in range(len(path)-1):
                            used_edges.add((path[i], path[i+1]))
                        found = True
                        break
                    for (u, v) in allowed:
                        if u == node and v not in visited:
                            visited.add(v)
                            q.append((v, path + [v]))
                edge_selection[(d_idx, timestep)] = used_edges

    # Phase 4: reconstruct srpaths
    srpaths = build_srpaths_from_edge_selection(edge_selection, demands_info)
    solution_file = f"solutions/{instance_name}-solution.json"
    save_srpaths(srpaths, solution_file)

    # Phase 5: run checker
    checker_out = run_checker(checker_path, net_file, scenario_file, tm_file, solution_file)

    # Save checker output per-instance
    checker_out_file = f"solutions/{instance_name}-checker.json"
    try:
        with open(checker_out_file, 'w') as f:
            json.dump(checker_out, f, indent=2)
    except Exception as e:
        print(f"Warning: failed to save checker output for {instance_name}: {e}")

    result = {
        'instance': instance_name,
        'status': 'SOLVED' if checker_out.get('returncode') == 0 else 'CHECKER_ERROR',
        'objective': None,
        'gap': None,
        'checker_output': checker_out
    }
    return result


def main():
    # Expect checker binary at checker/src/checker-v1.0.0-x86-64_linux
    checker_path = 'checker/src/checker-v1.0.0-x86-64_linux'
    ensure_solutions_dir()
    instances = [f"setA-{i:02d}" for i in range(1, 21)]

    results = []
    for instance in instances:
        print(f"Processing {instance}...")
        try:
            res = solve_instance(instance, checker_path)
            results.append(res)
            print(f"Done {instance}: status={res['status']}")
        except Exception as e:
            print(f"Error processing {instance}: {e}")
            results.append({'instance': instance, 'status': 'ERROR', 'error': str(e)})

    print_summary_report(results)
    save_results_json(results, 'results_summary.json')


if __name__ == '__main__':
    main()
