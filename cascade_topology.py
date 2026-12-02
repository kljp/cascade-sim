"""Physical links and deterministic routes for a CASCADE package."""

from collections import Counter, deque
from dataclasses import dataclass
from functools import cached_property, lru_cache
from math import isqrt

DEFAULT_CHIPLET_COUNT = 16
PACKAGE_RING = (4, 0, 1, 5, 6, 2, 3, 7, 11, 15, 14, 10, 9, 13, 12, 8)


def ring_edges(nodes):
    return tuple(zip(nodes, nodes[1:] + nodes[:1]))


@dataclass(frozen=True)
class Topology:
    group_rows: int
    group_cols: int
    clusters: tuple
    bridges: tuple
    package_ring: tuple

    @property
    def chiplets(self):
        return range(4 * len(self.clusters))

    @cached_property
    def edges(self):
        internal = (edge for cluster in self.clusters for edge in ring_edges(cluster))
        return frozenset(tuple(sorted(edge)) for edge in (*self.bridges, *internal))

    @cached_property
    def neighbors(self):
        result = {node: [] for node in self.chiplets}
        for a, b in self.edges:
            result[a].append(b)
            result[b].append(a)
        return {node: tuple(sorted(peers)) for node, peers in result.items()}

    @property
    def default_hosts(self):
        # Two west-edge ingress chiplets, nearest the vertical midpoint.
        return ((self.group_rows - 1) * 2 * self.group_cols,
                self.group_rows * 2 * self.group_cols)

    def coordinates(self, node):
        row, col = divmod(node, self.group_cols * 2)
        return row + 1, col + 1

    def chiplet(self, row, col):
        if not (1 <= row <= 2 * self.group_rows and 1 <= col <= 2 * self.group_cols):
            raise ValueError(f"Chiplet ({row},{col}) is outside the {2*self.group_rows}x{2*self.group_cols} package")
        return (row - 1) * 2 * self.group_cols + col - 1

    @lru_cache(maxsize=64)
    def paths_from(self, source):
        if source not in self.chiplets:
            raise ValueError(f"Unknown source chiplet {source}")
        paths = {source: ()}
        pending = deque([source])
        while pending:
            node = pending.popleft()
            for peer in self.neighbors[node]:
                if peer not in paths:
                    paths[peer] = paths[node] + ((node, peer),)
                    pending.append(peer)
        return paths

    def route(self, source, target):
        try:
            return self.paths_from(source)[target]
        except KeyError as error:
            raise ValueError(f"No physical D2D route from {source} to {target}") from error

    def ring_round(self, group):
        edges = ring_edges(group)
        if any(tuple(sorted(edge)) not in self.edges for edge in edges):
            raise ValueError("Collective ring uses an unconnected chiplet pair")
        return edges

    def communication_round(self, transfers, bandwidth, hop_latency):
        traffic = Counter()
        for edge, size in transfers:
            if tuple(sorted(edge)) not in self.edges:
                raise ValueError(f"Transfer uses an unconnected chiplet pair: {edge}")
            traffic[edge] += size
        return max(traffic.values(), default=0) / bandwidth + (hop_latency if traffic else 0)

    def report(self):
        return {
            "chiplet_grid": [2 * self.group_rows, 2 * self.group_cols],
            "group_grid": [self.group_rows, self.group_cols],
            "physical_links": len(self.edges),
            "physical_edges": [(self.coordinates(a), self.coordinates(b)) for a, b in sorted(self.edges)],
            "pipeline_bridges": [(self.coordinates(a), self.coordinates(b)) for a, b in self.bridges],
        }


@lru_cache(maxsize=16)
def package_topology(count=DEFAULT_CHIPLET_COUNT):
    if type(count) is not int or count < 4 or count % 4:
        raise ValueError("CASCADE chiplet count must be a positive multiple of 4")
    groups = count // 4
    rows = next(r for r in range(isqrt(groups), 0, -1) if groups % r == 0)
    cols = groups // rows
    clusters = {}
    ports = {}
    for r in range(rows):
        for c in range(cols):
            top_left = 4 * cols * r + 2 * c
            tl, tr, br, bl = ring = (top_left, top_left + 1, top_left + 2 * cols + 1, top_left + 2 * cols)
            clusters[r, c] = ring
            ports[r, c] = (tr, br, bl, tl) if (r + c) % 2 == 0 else (tl, tr, br, bl)
    order = tuple((r, c) for r in range(rows)
                  for c in (range(cols) if r % 2 == 0 else range(cols - 1, -1, -1)))
    bridges = []
    for (r, c), (north, east, south, west) in ports.items():
        if (r, c + 1) in ports:
            bridges.append((east, ports[r, c + 1][3]))
        if (r + 1, c) in ports:
            bridges.append((south, ports[r + 1, c][0]))
    if count == DEFAULT_CHIPLET_COUNT:
        # Preserve the established ring order and directions of the four bridges.
        bridges = [(5, 6), (7, 11), (10, 9), (8, 4)]
    return Topology(rows, cols, tuple(clusters[group] for group in order), tuple(bridges),
                    PACKAGE_RING if count == DEFAULT_CHIPLET_COUNT else ())


DEFAULT_TOPOLOGY = package_topology()
CHIPLETS = tuple(DEFAULT_TOPOLOGY.chiplets)
CLUSTERS = DEFAULT_TOPOLOGY.clusters
BRIDGES = DEFAULT_TOPOLOGY.bridges
DEFAULT_HOSTS = DEFAULT_TOPOLOGY.default_hosts
EDGES = DEFAULT_TOPOLOGY.edges
NEIGHBORS = DEFAULT_TOPOLOGY.neighbors
coordinates = DEFAULT_TOPOLOGY.coordinates
route = DEFAULT_TOPOLOGY.route
ring_round = DEFAULT_TOPOLOGY.ring_round
communication_round = DEFAULT_TOPOLOGY.communication_round
