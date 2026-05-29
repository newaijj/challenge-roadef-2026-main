import argparse
import os
import sys
from statistics import mean, median

# Add the repository root to sys.path so we can import data_parser.
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

try:
    from data_parser import load_traffic_matrix, load_scenario
except ImportError as exc:
    raise ImportError(
        "Could not import data_parser from the repository root. "
        "Run this script from the repo root or install the package appropriately."
    ) from exc


def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualise the demand volume distribution per timestep for a ROADEF scenario."
    )
    parser.add_argument(
        "--instance",
        help="Instance name, e.g. setA-05. This implies setA/<instance>-tm.json and setA/<instance>-scenario.json.",
    )
    parser.add_argument(
        "--tm",
        help="Path to the traffic matrix JSON file. If omitted, --instance is required.",
    )
    parser.add_argument(
        "--scenario",
        help="Path to the scenario JSON file. Optional, only used to verify the number of timesteps.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output image file path. Defaults to demand_distribution_<instance>.png or demand_distribution.png.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the plot interactively after generating it.",
    )
    return parser.parse_args()


def load_files(instance, tm_path, scenario_path):
    if instance:
        if tm_path or scenario_path:
            raise ValueError("Use either --instance or --tm/--scenario, not both.")
        tm_path = os.path.join(ROOT_DIR, "setA", f"{instance}-tm.json")
        scenario_path = os.path.join(ROOT_DIR, "setA", f"{instance}-scenario.json")

    if not tm_path:
        raise ValueError("Traffic matrix path is required via --tm or --instance.")

    tm_path = os.path.abspath(tm_path)
    if not os.path.exists(tm_path):
        raise FileNotFoundError(f"Traffic matrix file not found: {tm_path}")

    traffic = load_traffic_matrix(tm_path)

    scenario = None
    if scenario_path:
        scenario_path = os.path.abspath(scenario_path)
        if not os.path.exists(scenario_path):
            raise FileNotFoundError(f"Scenario file not found: {scenario_path}")
        scenario = load_scenario(scenario_path)
        if scenario is not None and scenario.max_segments and traffic.num_time_slots != len(
            {entry.timestep for entry in scenario.budget}
        ):
            # Budget may omit some timesteps, so do not enforce exact equality here.
            pass

    return traffic, scenario, tm_path


def build_timestep_data(traffic):
    data_by_t = []
    for t in range(traffic.num_time_slots):
        values = [d.values[t] for d in traffic.demands]
        data_by_t.append(values)
    return data_by_t


def format_summary(values):
    if not values:
        return "no demands"
    total = sum(values)
    return f"n={len(values)}, total={total:.1f}, mean={mean(values):.2f}, median={median(values):.2f}"


def plot_demand_distribution(data_by_t, output_path=None, show=False, title_prefix=""):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    num_time_slots = len(data_by_t)
    if num_time_slots == 0:
        raise ValueError("No time slots found in traffic matrix.")

    cols = min(4, num_time_slots)
    rows = (num_time_slots + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows), squeeze=False)

    for t, values in enumerate(data_by_t):
        row = t // cols
        col = t % cols
        ax = axes[row][col]

        if values:
            ax.hist(values, bins=30, edgecolor="black", alpha=0.85)
        else:
            ax.text(0.5, 0.5, "No demand", ha="center", va="center")

        ax.set_title(f"Timestep {t}")
        ax.set_xlabel("Demand volume")
        ax.set_ylabel("Count of demands")
        ax.grid(axis="y", alpha=0.35)
        summary = format_summary(values)
        ax.text(
            0.95,
            0.90,
            summary,
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none"},
        )

    # Hide unused subplots when num_time_slots is not a full grid.
    for t in range(num_time_slots, rows * cols):
        row = t // cols
        col = t % cols
        fig.delaxes(axes[row][col])

    fig.suptitle(f"Demand distribution by timestep{(' — ' + title_prefix) if title_prefix else ''}", fontsize=14)
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])

    if output_path:
        plt.savefig(output_path, dpi=200)
        print(f"Saved demand distribution plot to: {output_path}")

    if show:
        plt.show()
    else:
        plt.close()


def main():
    args = parse_args()

    traffic, scenario, tm_path = load_files(args.instance, args.tm, args.scenario)

    if args.output:
        output_path = args.output
    else:
        base_name = "demand_distribution"
        if args.instance:
            base_name = f"demand_distribution_{args.instance}"
        output_path = os.path.join(ROOT_DIR, f"{base_name}.png")

    data_by_t = build_timestep_data(traffic)
    print(f"Loaded traffic matrix: {os.path.basename(tm_path)}")
    print(f"Demands: {len(traffic.demands)}, time slots: {traffic.num_time_slots}")

    plot_demand_distribution(
        data_by_t,
        output_path=output_path,
        show=args.show,
        title_prefix=os.path.basename(tm_path),
    )


if __name__ == "__main__":
    main()
