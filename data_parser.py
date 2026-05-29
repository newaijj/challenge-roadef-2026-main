"""
Phase 1: Data Structures & Parsing

Defines Python classes for Network, TrafficMatrix, Scenario, and Solution.
Implements JSON loaders with validation.
"""

import json
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Set
import sys


@dataclass
class Link:
    """Represents a directed network link."""
    id: str
    from_node: str
    to_node: str
    capacity: float
    metric: float


@dataclass
class Network:
    """Represents the network topology."""
    nodes: List[str]
    links: List[Link]
    _node_set: Set[str] = field(default_factory=set, init=False)
    _adjacency: Dict[str, List[Link]] = field(default_factory=dict, init=False)

    def __post_init__(self):
        """Build index structures after initialization."""
        self._node_set = set(self.nodes)
        self._adjacency = {}
        for node in self.nodes:
            self._adjacency[node] = []
        for link in self.links:
            self._adjacency[link.from_node].append(link)

    def is_valid_node(self, node: str) -> bool:
        """Check if node exists in network."""
        return node in self._node_set

    def get_outgoing_links(self, node: str) -> List[Link]:
        """Get all outgoing links from a node."""
        return self._adjacency.get(node, [])

    def get_link(self, from_node: str, to_node: str) -> Optional[Link]:
        """Get link between two nodes, if exists."""
        for link in self._adjacency.get(from_node, []):
            if link.to_node == to_node:
                return link
        return None

    def get_capacity(self, from_node: str, to_node: str) -> Optional[float]:
        """Get capacity of link, if exists."""
        link = self.get_link(from_node, to_node)
        return link.capacity if link else None

    def get_metric(self, from_node: str, to_node: str) -> Optional[float]:
        """Get IGP metric of link, if exists."""
        link = self.get_link(from_node, to_node)
        return link.metric if link else None


@dataclass
class Demand:
    """Represents a traffic demand."""
    index: int
    source: str
    target: str
    values: List[float]  # Traffic values per timestep


@dataclass
class TrafficMatrix:
    """Represents the traffic matrix."""
    num_time_slots: int
    demands: List[Demand]

    def get_demand_traffic(self, demand_idx: int, time_slot: int) -> float:
        """Get traffic for demand at specific timestep."""
        if demand_idx < 0 or demand_idx >= len(self.demands):
            raise IndexError(f"Demand index {demand_idx} out of range")
        if time_slot < 0 or time_slot >= self.num_time_slots:
            raise IndexError(f"Time slot {time_slot} out of range")
        return self.demands[demand_idx].values[time_slot]


@dataclass
class BudgetEntry:
    """Budget constraint for a timestep."""
    timestep: int
    value: int  # Max number of routing changes


@dataclass
class Intervention:
    """Link failure intervention."""
    timestep: int
    blocked_links: List[str]  # Link IDs that are blocked


@dataclass
class Scenario:
    """Represents scenario constraints."""
    max_segments: int
    budget: List[BudgetEntry]
    interventions: List[Intervention]

    def get_budget(self, timestep: int) -> Optional[int]:
        """Get budget for a specific timestep."""
        for entry in self.budget:
            if entry.timestep == timestep:
                return entry.value
        return None

    def get_blocked_links(self, timestep: int) -> Set[str]:
        """Get set of blocked link IDs at a timestep."""
        blocked = set()
        for intervention in self.interventions:
            if intervention.timestep == timestep:
                blocked.update(intervention.blocked_links)
        return blocked


class DataValidationError(Exception):
    """Raised when data validation fails."""
    pass


def load_network(filename: str) -> Network:
    """
    Load network topology from JSON file.

    Args:
        filename: Path to net.json file

    Returns:
        Network object

    Raises:
        DataValidationError: If network data is invalid
    """
    with open(filename, 'r') as f:
        data = json.load(f)

    # Parse nodes
    nodes_data = data.get("nodes", [])
    nodes = []
    node_ids = set()
    for node in nodes_data:
        # Accept numeric or string ids; consider 0 a valid id
        node_id = node.get("id")
        if node_id is None:
            raise DataValidationError("Node missing 'id' field")
        if node_id in node_ids:
            raise DataValidationError(f"Duplicate node ID: {node_id}")
        nodes.append(node_id)
        node_ids.add(node_id)

    # Parse links
    links_data = data.get("links", [])
    links = []
    for link in links_data:
        link_id = link.get("id")
        from_node = link.get("from")
        to_node = link.get("to")
        capacity = link.get("capacity")
        metric = link.get("metric")

        if link_id is None or from_node is None or to_node is None or capacity is None or metric is None:
            raise DataValidationError("Link missing required fields (id, from, to, capacity, metric)")

        if from_node not in node_ids:
            raise DataValidationError(f"Link {link_id}: 'from' node {from_node} does not exist")
        if to_node not in node_ids:
            raise DataValidationError(f"Link {link_id}: 'to' node {to_node} does not exist")

        links.append(Link(
            id=link_id,
            from_node=from_node,
            to_node=to_node,
            capacity=float(capacity),
            metric=float(metric)
        ))

    network = Network(nodes=nodes, links=links)
    print(f"✓ Loaded network: {len(nodes)} nodes, {len(links)} links")
    return network


def load_traffic_matrix(filename: str) -> TrafficMatrix:
    """
    Load traffic matrix from JSON file.

    Args:
        filename: Path to tm.json file

    Returns:
        TrafficMatrix object

    Raises:
        DataValidationError: If traffic data is invalid
    """
    with open(filename, 'r') as f:
        data = json.load(f)

    num_time_slots = data.get("num_time_slots")
    if not isinstance(num_time_slots, int) or num_time_slots <= 0:
        raise DataValidationError("'num_time_slots' must be a positive integer")

    demands_data = data.get("demands", [])
    demands = []

    for idx, demand in enumerate(demands_data):
        source = demand.get("s")
        target = demand.get("t")
        values = demand.get("v", [])

        if source is None or target is None:
            raise DataValidationError(f"Demand {idx}: missing 's' or 't' field")

        if len(values) != num_time_slots:
            raise DataValidationError(
                f"Demand {idx}: traffic values length {len(values)} != num_time_slots {num_time_slots}"
            )

        demands.append(Demand(
            index=idx,
            source=source,
            target=target,
            values=[float(v) for v in values]
        ))

    traffic_matrix = TrafficMatrix(num_time_slots=num_time_slots, demands=demands)
    print(f"✓ Loaded traffic matrix: {len(demands)} demands, {num_time_slots} time slots")
    return traffic_matrix


def load_scenario(filename: str) -> Scenario:
    """
    Load scenario constraints from JSON file.

    Args:
        filename: Path to scenario.json file

    Returns:
        Scenario object

    Raises:
        DataValidationError: If scenario data is invalid
    """
    with open(filename, 'r') as f:
        data = json.load(f)

    max_segments = data.get("max_segments")
    if not isinstance(max_segments, int) or max_segments <= 0:
        raise DataValidationError("'max_segments' must be a positive integer")

    # Parse budget
    budget_data = data.get("budget", [])
    budget = []
    for entry in budget_data:
        timestep = entry.get("t")
        value = entry.get("value")
        if not isinstance(timestep, int) or not isinstance(value, int):
            raise DataValidationError("Budget entry must have integer 't' and 'value'")
        budget.append(BudgetEntry(timestep=timestep, value=value))

    # Parse interventions
    interventions_data = data.get("interventions", [])
    interventions = []
    for entry in interventions_data:
        timestep = entry.get("t")
        blocked_links = entry.get("links", [])
        if not isinstance(timestep, int):
            raise DataValidationError("Intervention must have integer 't'")
        interventions.append(Intervention(timestep=timestep, blocked_links=list(blocked_links)))

    scenario = Scenario(
        max_segments=max_segments,
        budget=budget,
        interventions=interventions
    )
    print(f"✓ Loaded scenario: max_segments={max_segments}, {len(budget)} budget entries, {len(interventions)} interventions")
    return scenario


def validate_data_consistency(network: Network, traffic_matrix: TrafficMatrix) -> None:
    """
    Validate that traffic matrix demands reference valid nodes.

    Args:
        network: Network object
        traffic_matrix: TrafficMatrix object

    Raises:
        DataValidationError: If data is inconsistent
    """
    for demand in traffic_matrix.demands:
        if not network.is_valid_node(demand.source):
            raise DataValidationError(f"Demand {demand.index}: source node {demand.source} not in network")
        if not network.is_valid_node(demand.target):
            raise DataValidationError(f"Demand {demand.index}: target node {demand.target} not in network")

    print(f"✓ Data consistency validated")
