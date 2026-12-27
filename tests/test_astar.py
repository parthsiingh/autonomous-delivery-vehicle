"""Phase 2 map and A* tests."""

from collections import deque
import pytest
from src.astar import find_path, manhattan, path_to_waypoints
from src.map import DEFAULT_MAP, DeliveryMap


def test_map_cells_and_intersection():
    city = DEFAULT_MAP
    assert (city.width, city.height) == (20, 14)
    assert city.is_walkable(city.start)
    assert city.is_walkable(city.destination)
    assert city.is_obstacle((8, 5))
    assert city.is_boundary((0, 0))
    assert not city.is_drivable_position((-0.1, 5.5))
    assert city.is_drivable_position(city.cell_center(city.start))
    assert len(city.neighbors((10, 6))) == 4


def test_valid_path_avoids_blocked_cells_and_is_shortest():
    city = DEFAULT_MAP
    path = find_path(city)
    assert path[0] == city.start and path[-1] == city.destination
    assert all(city.is_walkable(cell) for cell in path)
    assert all(manhattan(a, b) == 1 for a, b in zip(path, path[1:]))
    assert (8, 5) not in path

    # Independent breadth-first search verifies shortest unit-cost length.
    queue = deque([(city.start, 0)])
    seen = {city.start}
    shortest = None
    while queue:
        cell, steps = queue.popleft()
        if cell == city.destination:
            shortest = steps
            break
        for neighbor in city.neighbors(cell):
            if neighbor not in seen:
                seen.add(neighbor)
                queue.append((neighbor, steps + 1))
    assert len(path) - 1 == shortest


def test_unreachable_and_invalid_goals():
    isolated = DeliveryMap(("#####", "#.#.#", "#####"), (1, 1), (3, 1))
    assert find_path(isolated) == []
    assert find_path(DEFAULT_MAP, goal=(0, 0)) == []
    assert find_path(DEFAULT_MAP, goal=(100, 100)) == []


def test_waypoints_and_ascii_route():
    city = DEFAULT_MAP
    assert find_path(city, city.start, city.start) == [city.start]
    path = find_path(city)
    waypoints = path_to_waypoints(city, path)
    assert waypoints[0] == (3.5, 3.5)
    assert waypoints[-1] == (16.5, 10.5)
    assert len(waypoints) == len(path)
    display = city.render_ascii(path)
    assert "S" in display and "G" in display and "*" in display
    with pytest.raises(ValueError):
        path_to_waypoints(city, [(0, 0)])


def test_bad_map_rejected():
    with pytest.raises(ValueError):
        DeliveryMap(("..", "."), (0, 0), (1, 0))
    with pytest.raises(ValueError):
        DeliveryMap((".?",), (0, 0), (0, 0))
