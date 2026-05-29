"""
Precompute and cache Phase 2 (ECMP flow fractions) for all setA instances.

Run once before main.py to populate the cache directory:
    python precompute_ecmp.py

Cached files are stored as cache/setA-XX-ecmp.pkl. main.py will load them
automatically instead of recomputing. Re-run this script with --force to
overwrite existing cache files.
"""

import os
import sys
import time

from data_parser import load_network, load_traffic_matrix, load_scenario
from path_enum import compute_ecmp_fractions, save_ecmp_cache

CACHE_DIR = 'cache'
NUM_INSTANCES = 20
FORCE = '--force' in sys.argv


def precompute(instance_name: str) -> None:
    cache_path = os.path.join(CACHE_DIR, f"{instance_name}-ecmp.pkl")

    if os.path.exists(cache_path) and not FORCE:
        print(f"  {instance_name}: cache exists, skipping  ({cache_path})")
        return

    net_f = f"setA/{instance_name}-net.json"
    tm_f  = f"setA/{instance_name}-tm.json"
    sc_f  = f"setA/{instance_name}-scenario.json"

    for path in (net_f, tm_f, sc_f):
        if not os.path.exists(path):
            print(f"  {instance_name}: input file not found ({path}), skipping")
            return

    print(f"  {instance_name}: computing...", end=' ', flush=True)
    t0 = time.time()

    network  = load_network(net_f)
    traffic  = load_traffic_matrix(tm_f)
    scenario = load_scenario(sc_f)

    flow_fractions, shortest_dist = compute_ecmp_fractions(network, scenario)
    save_ecmp_cache(flow_fractions, shortest_dist, cache_path)

    elapsed = time.time() - t0
    print(f"done in {elapsed:.1f}s  →  {cache_path}")


def main():
    os.makedirs(CACHE_DIR, exist_ok=True)
    print(f"Precomputing Phase 2 ECMP fractions for all setA instances "
          f"({'force-overwrite' if FORCE else 'skip existing'})...\n")

    for i in range(1, NUM_INSTANCES + 1):
        precompute(f"setA-{i:02d}")

    print("\nDone.")


if __name__ == '__main__':
    main()
