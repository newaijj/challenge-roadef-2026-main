"""
Phase 5: Checker Integration and Orchestration (main)

Provides helper to run the checker binary and the main orchestration entrypoint.
"""

import subprocess
import json
import os
from typing import Dict, Any


def run_checker(checker_path: str, net_file: str, scenario_file: str, tm_file: str, solution_file: str) -> Dict[str, Any]:
    """Run the checker binary and return parsed JSON output if available.

    Args:
        checker_path: path to checker binary
        net_file: path to net.json
        scenario_file: path to scenario.json
        tm_file: path to tm.json
        solution_file: path to solution file (srpaths.json)

    Returns:
        Parsed checker output as dict; if checker doesn't emit JSON, returns raw stdout
    """
    if not os.path.exists(checker_path):
        raise FileNotFoundError(f"Checker binary not found at {checker_path}")

    # Use long-form flags as expected by the checker: --net, --tm, --scenario, --srpaths
    cmd = [checker_path, "--net", net_file, "--tm", tm_file, "--scenario", scenario_file, "--srpaths", solution_file]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except Exception as e:
        return {"error": str(e)}

    stdout = proc.stdout
    stderr = proc.stderr
    rc = proc.returncode

    out = {"returncode": rc, "stdout": stdout, "stderr": stderr}

    # Try to parse stdout as JSON — checker emits JSON on success/failure
    parsed = None
    if stdout:
        try:
            parsed = json.loads(stdout)
            out["parsed"] = parsed
        except Exception:
            out["parsed"] = None
    else:
        out["parsed"] = None

    return out


def print_summary_report(results: list) -> None:
    print("\nSummary Report:\n")
    for r in results:
        instance = r.get('instance')
        status = r.get('status')
        obj = r.get('objective')
        gap = r.get('gap')
        print(f"{instance}: {status}, objective={obj}, gap={gap}")


def save_results_json(results: list, output_file: str) -> None:
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)


# Main orchestration (lightweight) — will be invoked by main.py
if __name__ == '__main__':
    print('checker_runner module; import and call run_checker() from main script')
