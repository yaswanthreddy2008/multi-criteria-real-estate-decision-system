"""CO2: A* search and an admissible Manhattan-distance heuristic."""

import heapq
import time

from models import CityGraph, Point


def manhattan_distance(first: Point, second: Point) -> int:
    """Estimate remaining grid steps without overestimating the real path."""

    return abs(first.row - second.row) + abs(first.column - second.column)


def find_commute(graph: CityGraph, start: Point) -> tuple[int | None, list[Point], dict]:
    """Find the shortest commute from a property to the city center.

    A* expands the point with the smallest:
        estimated total cost = cost so far + Manhattan heuristic

    Complexity: O((V + E) log V) time and O(V) space.
    """

    start_time = time.perf_counter()
    goal = graph.city_center

    # Heap entries are: (estimated total steps, tie breaker, current point).
    frontier = [(0, 0, start)]
    previous: dict[Point, Point] = {}
    cost_so_far: dict[Point, int] = {start: 0}
    visited: set[Point] = set()
    counter = 0
    nodes_expanded = 0

    while frontier:
        _, _, current = heapq.heappop(frontier)
        if current in visited:
            continue

        visited.add(current)
        nodes_expanded += 1

        if current == goal:
            path = build_path(previous, current)
            runtime_ms = (time.perf_counter() - start_time) * 1000
            profile = {
                "nodes_expanded": nodes_expanded,
                "runtime_ms": round(runtime_ms, 3),
            }
            return cost_so_far[current] * graph.minutes_per_road, path, profile

        for neighbor in graph.roads.get(current, []):
            new_cost = cost_so_far[current] + 1

            if neighbor not in cost_so_far or new_cost < cost_so_far[neighbor]:
                cost_so_far[neighbor] = new_cost
                previous[neighbor] = current
                heuristic = manhattan_distance(neighbor, goal)
                estimated_total = new_cost + heuristic
                counter += 1
                heapq.heappush(frontier, (estimated_total, counter, neighbor))

    runtime_ms = (time.perf_counter() - start_time) * 1000
    return None, [], {
        "nodes_expanded": nodes_expanded,
        "runtime_ms": round(runtime_ms, 3),
    }


def build_path(previous: dict[Point, Point], current: Point) -> list[Point]:
    """Reconstruct the path found by A*."""

    path = [current]
    while current in previous:
        current = previous[current]
        path.append(current)
    path.reverse()
    return path

