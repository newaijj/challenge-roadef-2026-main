"""
save_and_visualise.py

Archives all current solutions to a timestamped folder and generates a
visualisation of key metrics across all instances.

Usage:
    python save_and_visualise.py [--solutions-dir SOLUTIONS_DIR] [--archive-dir ARCHIVE_DIR]
"""

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_checker_results(solutions_dir: Path) -> dict:
    """Return a dict keyed by instance name with parsed checker data."""
    results = {}
    for f in sorted(solutions_dir.glob("*-checker.json")):
        instance = f.stem.replace("-checker", "")
        with open(f) as fh:
            raw = json.load(fh)
        parsed = raw.get("parsed", {})
        if parsed:
            results[instance] = parsed
    return results


# ---------------------------------------------------------------------------
# Archive
# ---------------------------------------------------------------------------

def archive_solutions(solutions_dir: Path, archive_dir: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = archive_dir / timestamp
    dest.mkdir(parents=True, exist_ok=True)
    count = 0
    for f in solutions_dir.iterdir():
        if f.is_file():
            shutil.copy2(f, dest / f.name)
            count += 1
    print(f"[archive] Saved {count} files → {dest}")
    return dest


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

METRIC_LABELS = {
    "total_cost":     "Total cost (# rerouted SR-paths)",
    "total_srpaths":  "Total SR-paths",
    "mlu_t0":         "MLU at t=0",
    "mlu_t1":         "MLU at t=1",
    "inv_load_cost_t0": "Inv-load cost at t=0",
    "inv_load_cost_t1": "Inv-load cost at t=1",
    "jain_t0":        "Jain index at t=0",
    "jain_t1":        "Jain index at t=1",
}

LOWER_IS_BETTER = {"total_cost", "mlu_t0", "mlu_t1", "inv_load_cost_t0", "inv_load_cost_t1"}


def extract_metrics(parsed: dict) -> dict:
    objs = {int(o["t"]): o for o in parsed.get("objectives", [])}
    return {
        "valid":              parsed.get("valid", False),
        "total_cost":         parsed.get("total_cost", 0),
        "total_srpaths":      parsed.get("total_srpaths", 0),
        "total_segments":     parsed.get("total_segments", 0),
        "mlu_t0":             objs.get(0, {}).get("mlu"),
        "mlu_t1":             objs.get(1, {}).get("mlu"),
        "inv_load_cost_t0":   objs.get(0, {}).get("inv_load_cost"),
        "inv_load_cost_t1":   objs.get(1, {}).get("inv_load_cost"),
        "jain_t0":            objs.get(0, {}).get("jain_index"),
        "jain_t1":            objs.get(1, {}).get("jain_index"),
    }


def bar_color(metric_key: str, value: float, ref: float = 1.0) -> str:
    """Return a colour hint for a metric bar."""
    if metric_key in ("mlu_t0", "mlu_t1"):
        if value > 1.0:
            return "#e74c3c"   # infeasible / over capacity
        if value > 0.85:
            return "#e67e22"
        return "#2ecc71"
    return "#3498db"


def visualise(results: dict, out_path: Path) -> None:
    instances = list(results.keys())
    metrics_list = [extract_metrics(results[i]) for i in instances]

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    fig.suptitle("ROADEF 2026 – Solution Metrics Overview", fontsize=15, fontweight="bold", y=1.01)

    plot_keys = [
        ("total_cost",       axes[0, 0]),
        ("total_srpaths",    axes[0, 1]),
        ("mlu_t0",           axes[0, 2]),
        ("mlu_t1",           axes[0, 3]),
        ("inv_load_cost_t0", axes[1, 0]),
        ("inv_load_cost_t1", axes[1, 1]),
        ("jain_t0",          axes[1, 2]),
        ("jain_t1",          axes[1, 3]),
    ]

    short_names = [i.replace("setA-", "A-") for i in instances]

    for key, ax in plot_keys:
        values = [m[key] for m in metrics_list]
        colors = [bar_color(key, v) for v in values]

        bars = ax.bar(short_names, values, color=colors, edgecolor="white", linewidth=0.8)

        # Annotate bars with value
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() * 1.01,
                f"{val:.3g}",
                ha="center", va="bottom", fontsize=7.5
            )

        # Reference line at 1.0 for MLU plots
        if key in ("mlu_t0", "mlu_t1"):
            ax.axhline(1.0, color="#e74c3c", linewidth=1.2, linestyle="--", label="capacity limit")
            ax.legend(fontsize=7)

        ax.set_title(METRIC_LABELS[key], fontsize=9, fontweight="bold")
        ax.set_xlabel("Instance", fontsize=8)
        ax.tick_params(axis="x", labelsize=8)
        ax.tick_params(axis="y", labelsize=8)
        ax.set_ylim(bottom=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Summary table below
    fig.tight_layout()

    # Add a validity indicator row
    validity_text = "  |  ".join(
        f"{short_names[i]}: {'✓ valid' if metrics_list[i]['valid'] else '✗ invalid'}"
        for i in range(len(instances))
    )
    fig.text(0.5, -0.01, validity_text, ha="center", fontsize=9,
             color="#27ae60" if all(m["valid"] for m in metrics_list) else "#e74c3c")

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"[visualise] Plot saved → {out_path}")


# ---------------------------------------------------------------------------
# Summary table (console)
# ---------------------------------------------------------------------------

def print_summary(results: dict) -> None:
    header = f"{'Instance':<15} {'Valid':>6} {'Cost':>6} {'SR-paths':>9} {'Segs':>7} {'MLU t=0':>9} {'MLU t=1':>9} {'Jain t=0':>9} {'Jain t=1':>9}"
    print()
    print(header)
    print("-" * len(header))
    for instance, parsed in results.items():
        m = extract_metrics(parsed)
        print(
            f"{instance:<15}"
            f" {'✓' if m['valid'] else '✗':>6}"
            f" {m['total_cost']:>6}"
            f" {m['total_srpaths']:>9}"
            f" {m['total_segments']:>7}"
            f" {m['mlu_t0']:>9.4f}"
            f" {m['mlu_t1']:>9.4f}"
            f" {m['jain_t0']:>9.4f}"
            f" {m['jain_t1']:>9.4f}"
        )
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Archive solutions and visualise results.")
    parser.add_argument(
        "--solutions-dir", default="solutions",
        help="Directory containing solution and checker JSON files (default: solutions/)"
    )
    parser.add_argument(
        "--archive-dir", default="solutions/archive",
        help="Root directory for timestamped archives (default: solutions/archive/)"
    )
    parser.add_argument(
        "--plot-out", default=None,
        help="Path for the output plot (default: solutions/archive/<timestamp>/results.png)"
    )
    parser.add_argument(
        "--no-archive", action="store_true",
        help="Skip archiving; only visualise"
    )
    args = parser.parse_args()

    solutions_dir = Path(args.solutions_dir)
    archive_dir   = Path(args.archive_dir)

    results = load_checker_results(solutions_dir)
    if not results:
        print(f"No checker JSON files found in {solutions_dir}. Exiting.")
        return

    print_summary(results)

    if args.no_archive:
        plot_out = Path(args.plot_out) if args.plot_out else Path("results.png")
    else:
        archive_dest = archive_solutions(solutions_dir, archive_dir)
        plot_out = Path(args.plot_out) if args.plot_out else archive_dest / "results.png"

    visualise(results, plot_out)

    # Also copy the plot to solutions/ root for quick access
    top_level_plot = solutions_dir / "results_latest.png"
    shutil.copy2(plot_out, top_level_plot)
    print(f"[visualise] Latest plot also at → {top_level_plot}")


if __name__ == "__main__":
    main()
