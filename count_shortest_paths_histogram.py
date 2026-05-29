import argparse
import json
import os
import sys
from collections import defaultdict
from heapq import heappop, heappush

try:
    import matplotlib.pyplot as plt
except ImportError as exc:
    raise ImportError(
        "matplotlib is required to run this script. Install it with `python -m pip install matplotlib`."
    ) from exc


def load_graph(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    directed = data.get("directed", False)
    nodes = [node["id"] for node in data.get("nodes", [])]
    edges = data.get("links", [])

    adjacency = {node_id: [] for node_id in nodes}
    for edge in edges:
        src = edge["from"]
        dst = edge["to"]
        weight = edge.get("metric", 1)
        capacity = edge.get("capacity")
        adjacency[src].append((dst, weight, capacity))
        if not directed:
            adjacency[dst].append((src, weight, capacity))

    return adjacency, directed


def count_shortest_paths_from_source(adjacency, source):
    dist = {node: float("inf") for node in adjacency}
    count = {node: 0 for node in adjacency}

    dist[source] = 0
    count[source] = 1
    heap = [(0, source)]

    while heap:
        current_dist, node = heappop(heap)
        if current_dist > dist[node]:
            continue

        for neighbor, weight, _capacity in adjacency[node]:
            path_dist = current_dist + weight
            if path_dist < dist[neighbor]:
                dist[neighbor] = path_dist
                count[neighbor] = count[node]
                heappush(heap, (path_dist, neighbor))
            elif path_dist == dist[neighbor]:
                count[neighbor] += count[node]

    return dist, count


def compute_all_pairs_shortest_path_counts(adjacency):
    all_pairs = {}
    for source in adjacency:
        _, count = count_shortest_paths_from_source(adjacency, source)
        for target, num_paths in count.items():
            if source == target:
                continue
            all_pairs[(source, target)] = num_paths
    return all_pairs


def plot_histogram(path_counts, output_path=None, show=False):
    values = list(path_counts.values())
    if not values:
        raise ValueError("No path counts to plot.")

    min_val = min(values)
    max_val = max(values)
    bins = range(min_val, max_val + 2)

    plt.figure(figsize=(10, 6))
    plt.hist(values, bins=bins, edgecolor="black", align="left")
    plt.xticks(bins)
    plt.xlabel("Number of shortest paths")
    plt.ylabel("Number of vertex pairs")
    plt.title("Histogram of Shortest Path Counts for Unique Vertex Pairs")
    plt.grid(axis="y", alpha=0.35)

    if output_path:
        plt.tight_layout()
        plt.savefig(output_path, dpi=200)
        print(f"Histogram saved to: {output_path}")

    if show:
        plt.show()
    else:
        plt.close()


def summarize_counts(path_counts):
    histogram = defaultdict(int)
    for count in path_counts.values():
        histogram[count] += 1

    summary = sorted(histogram.items())
    print("Unique shortest path counts and pair frequencies:")
    for num_paths, frequency in summary:
        print(f"  {num_paths} shortest path(s): {frequency} pair(s)")
    print()
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Construct a graph from a JSON network file, count shortest paths between all pairs, and plot a histogram."
    )
    parser.add_argument(
        "--input",
        default="setA/setA-01-net.json",
        help="Path to the network JSON file. Default: setA/setA-01-net.json",
    )
    parser.add_argument(
        "--output",
        default="shortest_path_counts_histogram.png",
        help="Output image file path for the histogram.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display the histogram interactively after generating it.",
    )
    args = parser.parse_args()

    input_path = os.path.abspath(args.input)
    if not os.path.exists(input_path):
        print(f"Error: input file not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading graph from: {input_path}")
    adjacency, directed = load_graph(input_path)
    print(f"Directed graph: {directed}")
    print(f"Nodes: {len(adjacency)}")
    edge_count = sum(len(neighbors) for neighbors in adjacency.values())
    print(f"Edges: {edge_count}")

    path_counts = compute_all_pairs_shortest_path_counts(adjacency)
    summary = summarize_counts(path_counts)

    if args.output:
        plot_histogram(path_counts, output_path=args.output, show=args.show)

    print("Done.")


if __name__ == "__main__":
    main()
