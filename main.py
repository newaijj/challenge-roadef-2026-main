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
import traceback

from data_parser import load_network, load_traffic_matrix, load_scenario, validate_data_consistency
from solution_formatter import build_srpaths_from_waypoints, save_srpaths
from checker_runner import run_checker, print_summary_report, save_results_json

from path_enum import compute_ecmp_fractions, save_ecmp_cache, load_ecmp_cache
from solver import CPLEXSolver
from waypoint_filter import compute_waypoint_sets

SOLVER_TIMEOUT_SECONDS = 60
CACHE_DIR = 'cache'


def ensure_solutions_dir():
    os.makedirs('solutions', exist_ok=True)


def solve_instance(instance_name: str, checker_path: str,
                   centrality_k: int = None,
                   stretch_factor: float = None,
                   max_segments: int = None) -> Dict[str, Any]:
    net_file = f"setA/{instance_name}-net.json"
    tm_file = f"setA/{instance_name}-tm.json"
    scenario_file = f"setA/{instance_name}-scenario.json"

    # Phase 1: parse
    network = load_network(net_file)
    traffic = load_traffic_matrix(tm_file)
    scenario = load_scenario(scenario_file)
    validate_data_consistency(network, traffic)

    # Phase 2: load ECMP flow fractions from cache, or compute and save them
    cache_path = os.path.join(CACHE_DIR, f"{instance_name}-ecmp.pkl")
    if os.path.exists(cache_path):
        print(f"  Loading Phase 2 cache: {cache_path}")
        flow_fractions_by_time, shortest_dist = load_ecmp_cache(cache_path)
    else:
        flow_fractions_by_time, shortest_dist = compute_ecmp_fractions(network, scenario)
        os.makedirs(CACHE_DIR, exist_ok=True)
        save_ecmp_cache(flow_fractions_by_time, shortest_dist, cache_path)
        print(f"  Saved Phase 2 cache: {cache_path}")

    # Phase 2b: optional waypoint filtering
    # Build all-pairs forward/reverse distance dicts required by the filters.
    # These are derived from shortest_dist which stores flat (s,t)->dist entries.
    waypoint_sets = None
    if centrality_k is not None or stretch_factor is not None:
        nodes = network.nodes
        # Reconstruct dist_from[u][v] and dist_to[v][u] from shortest_dist flat dict.
        dist_from = {u: {} for u in nodes}
        dist_to   = {v: {} for v in nodes}
        for (s, t), d in shortest_dist.items():
            dist_from[s][t] = d
            dist_to[t][s]   = d

        waypoint_sets = compute_waypoint_sets(
            demands=traffic.demands,
            nodes=nodes,
            dist_from=dist_from,
            dist_to=dist_to,
            centrality_k=centrality_k,
            stretch_factor=stretch_factor,
            network=network if centrality_k is not None else None,
        )

    # Phase 3: CPLEX solver (waypoint formulation)
    solver = CPLEXSolver(network, traffic, scenario, time_limit=SOLVER_TIMEOUT_SECONDS,
                         max_segments=max_segments)
    try:
        segment_paths = solver.build_and_solve(
            flow_fractions_by_time, shortest_dist, waypoint_sets=waypoint_sets
        )
        if not segment_paths:
            raise RuntimeError("Solver returned empty solution")
    except Exception as e:
        traceback.print_exc()
        print(f"CPLEX solver failed or not available: {e}. Falling back to direct routing.")
        # Greedy fallback: route each demand directly (source -> target), no intermediate waypoints
        segment_paths = {
            (d_idx, t): []  # direct routing: no intermediate waypoints
            for d_idx, demand in enumerate(traffic.demands)
            for t in range(traffic.num_time_slots)
        }

    # Phase 4: reconstruct srpaths
    srpaths = build_srpaths_from_waypoints(segment_paths)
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
    import argparse
    parser = argparse.ArgumentParser(description="Solve ROADEF 2026 instances.")
    parser.add_argument(
        "--instance", "-i",
        help="Run a single instance, e.g. setA-03 or 3",
    )
    parser.add_argument(
        "--centrality-k", type=int, default=None, metavar="K",
        help=(
            "Restrict waypoints to the top-K nodes by directed weighted betweenness "
            "centrality (global filter shared across all demands). "
            "E.g. --centrality-k 20. Disabled by default."
        ),
    )
    parser.add_argument(
        "--stretch", type=float, default=None, metavar="S",
        help=(
            "Restrict waypoints to nodes within (1+S)*d* of the direct path for each "
            "demand, where d* is the shortest-path distance from source to target. "
            "S=0 keeps only on-path nodes; S=0.5 allows up to 50%% detour. "
            "Disabled by default."
        ),
    )
    parser.add_argument(
        "--max-segments", type=int, default=None, metavar="M",
        help=(
            "Override the scenario's max_segments value for the MIP solver. "
            "Defaults to None (use the value from the scenario file)."
        ),
    )
    args = parser.parse_args()

    checker_path = 'checker/src/checker-v1.0.0-x86-64_linux'
    ensure_solutions_dir()

    if args.instance:
        # Accept bare numbers ("3"), zero-padded ("03"), or full names ("setA-03")
        raw = args.instance.strip()
        if raw.isdigit():
            raw = f"setA-{int(raw):02d}"
        elif not raw.startswith("setA-"):
            raw = f"setA-{raw}"
        instances = [raw]
    else:
        instances = [f"setA-{i:02d}" for i in range(1, 21)]

    results = []
    for instance in instances:
        print(f"Processing {instance}...")
        try:
            res = solve_instance(
                instance, checker_path,
                centrality_k=args.centrality_k,
                stretch_factor=args.stretch,
                max_segments=args.max_segments,
            )
            results.append(res)
            print(f"Done {instance}: status={res['status']}")
        except Exception as e:
            print(f"Error processing {instance}: {e}")
            results.append({'instance': instance, 'status': 'ERROR', 'error': str(e)})

    print_summary_report(results)
    save_results_json(results, 'results_summary.json')


if __name__ == '__main__':
    main()
