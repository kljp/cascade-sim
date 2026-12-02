"""Physical links and deterministic communication routes for one CASCADE package."""

from collections import Counter, deque
from functools import lru_cache

CHIPLETS = tuple(range(16))
# Clockwise ring order within each 2x2 pipeline stage.
CLUSTERS = ((0, 1, 5, 4), (2, 3, 7, 6), (10, 11, 15, 14), (8, 9, 13, 12))
BRIDGES = ((5, 6), (7, 11), (10, 9), (8, 4))
PACKAGE_RING = (4, 0, 1, 5, 6, 2, 3, 7, 11, 15, 14, 10, 9, 13, 12, 8)
DEFAULT_HOSTS = (4, 8)


def ring_edges(nodes):
    return tuple(zip(nodes, nodes[1:] + nodes[:1]))


EDGES = frozenset(tuple(sorted(edge))
                  for edge in (*BRIDGES, *(edge for group in CLUSTERS for edge in ring_edges(group))))
NEIGHBORS = {node: tuple(other for other in CHIPLETS if tuple(sorted((node, other))) in EDGES)
             for node in CHIPLETS}


def coordinates(node):
    row, col = divmod(node, 4)
    return row + 1, col + 1


@lru_cache(maxsize=None)
def route(source, target):
    pending = deque([(source, ())])
    seen = {source}
    while pending:
        node, path = pending.popleft()
        if node == target:
            return path
        for neighbor in NEIGHBORS[node]:
            if neighbor not in seen:
                seen.add(neighbor)
                pending.append((neighbor, path + ((node, neighbor),)))
    raise ValueError(f"No physical D2D route from {source} to {target}")


def ring_round(group):
    edges = ring_edges(group)
    if any(tuple(sorted(edge)) not in EDGES for edge in edges):
        raise ValueError("Collective ring uses an unconnected chiplet pair")
    return edges


def communication_round(transfers, bandwidth, hop_latency):
    """Schedule one direct-link round, serializing traffic on each directed link."""
    traffic = Counter()
    for edge, size in transfers:
        if tuple(sorted(edge)) not in EDGES:
            raise ValueError(f"Transfer uses an unconnected chiplet pair: {edge}")
        traffic[edge] += size
    return max(traffic.values(), default=0) / bandwidth + (hop_latency if traffic else 0)
