"""Count the maximum number of vertex-disjoint left-to-right paths."""

import json
import sys
from collections import deque

from simulation.bonds import Lattice


def crossing_count(lattice: Lattice) -> int:
    size = lattice.size
    source = 2 * size * size
    sink = source + 1
    residual = [{} for _ in range(sink + 1)]

    def add_arc(start, end):
        residual[start][end] = 1
        residual[end][start] = 0

    # A vertex may carry one unit of flow, including on the boundaries.
    for vertex in range(size * size):
        add_arc(2 * vertex, 2 * vertex + 1)
    for left in range(0, size * size, size):
        add_arc(source, 2 * left)
        add_arc(2 * (left + size - 1) + 1, sink)
    for first, second in lattice.open_edges():
        add_arc(2 * first + 1, 2 * second)
        add_arc(2 * second + 1, 2 * first)

    count = 0
    while True:
        parent = {source: source}
        queue = deque([source])
        while queue and sink not in parent:
            start = queue.popleft()
            for end, capacity in residual[start].items():
                if capacity and end not in parent:
                    parent[end] = start
                    queue.append(end)
        if sink not in parent:
            return count
        end = sink
        while end != source:
            start = parent[end]
            residual[start][end] -= 1
            residual[end][start] += 1
            end = start
        count += 1


if __name__ == "__main__":
    for line in sys.stdin:
        if line.strip():
            record = json.loads(line)
            record["crossings"] = crossing_count(Lattice.from_record(record))
            print(json.dumps(record))
