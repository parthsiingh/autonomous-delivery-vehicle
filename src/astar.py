"""A* shortest-path planner for a four-neighbor unit-cost road grid."""

from heapq import heappop, heappush
from .map import Cell, DeliveryMap, WorldPoint


def manhattan(a: Cell, b: Cell) -> int:
    """Admissible, consistent distance for four-directional unit-cost moves."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def find_path(city_map: DeliveryMap, start: Cell | None = None, goal: Cell | None = None) -> list[Cell]:
    """Return an ordered shortest path, or [] if blocked or unreachable."""
    start = city_map.start if start is None else start
    goal = city_map.destination if goal is None else goal
    if not city_map.is_walkable(start) or not city_map.is_walkable(goal):
        return []
    frontier: list[tuple[int, int, int, Cell]] = [(manhattan(start, goal), 0, 0, start)]
    cost: dict[Cell, int] = {start: 0}
    parent: dict[Cell, Cell] = {}
    closed: set[Cell] = set()
    serial = 0
    while frontier:
        _, path_cost, _, current = heappop(frontier)
        if current in closed or path_cost != cost[current]:
            continue
        if current == goal:
            path = [goal]
            while path[-1] != start:
                path.append(parent[path[-1]])
            return path[::-1]
        closed.add(current)
        for neighbor in city_map.neighbors(current):
            if neighbor in closed:
                continue
            candidate = path_cost + 1
            if candidate < cost.get(neighbor, float("inf")):
                cost[neighbor] = candidate
                parent[neighbor] = current
                serial += 1
                heappush(frontier, (candidate + manhattan(neighbor, goal), candidate, serial, neighbor))
    return []


def path_to_waypoints(city_map: DeliveryMap, path: list[Cell]) -> list[WorldPoint]:
    """Convert a valid grid route to world-coordinate cell centers."""
    if any(not city_map.is_walkable(cell) for cell in path):
        raise ValueError("Path contains a blocked cell")
    return [city_map.cell_center(cell) for cell in path]
