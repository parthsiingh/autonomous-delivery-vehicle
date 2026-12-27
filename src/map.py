"""Original delivery map. Cells: road '.', boundary '#', obstacle 'X'."""

from dataclasses import dataclass
from math import floor
from typing import TypeAlias

Cell: TypeAlias = tuple[int, int]  # column, row
WorldPoint: TypeAlias = tuple[float, float]

DEFAULT_ROADS = (
    "####################",
    "####################",
    "##...####...########",
    "##...####...########",
    "##...####...########",
    "##......X.........##",
    "##....X.......X...##",
    "##................##",
    "##...####...########",
    "##...####.........##",
    "##...####.....X...##",
    "##...####.........##",
    "####################",
    "####################",
)


@dataclass(frozen=True)
class DeliveryMap:
    """Rectangular unit-grid road network with a start and delivery cell."""

    rows: tuple[str, ...]
    start: Cell
    destination: Cell

    def __post_init__(self) -> None:
        if not self.rows or not self.rows[0]:
            raise ValueError("Map needs a nonempty row")
        if any(len(row) != len(self.rows[0]) for row in self.rows):
            raise ValueError("Map rows must have equal width")
        if any(char not in ".#X" for row in self.rows for char in row):
            raise ValueError("Map cells must be '.', '#', or 'X'")
        if not self.is_walkable(self.start) or not self.is_walkable(self.destination):
            raise ValueError("Start and destination must be drivable")

    @property
    def width(self) -> int:
        return len(self.rows[0])

    @property
    def height(self) -> int:
        return len(self.rows)

    def in_bounds(self, cell: Cell) -> bool:
        x, y = cell
        return 0 <= x < self.width and 0 <= y < self.height

    def is_walkable(self, cell: Cell) -> bool:
        x, y = cell
        return self.in_bounds(cell) and self.rows[y][x] == "."

    def is_obstacle(self, cell: Cell) -> bool:
        x, y = cell
        return self.in_bounds(cell) and self.rows[y][x] == "X"

    def is_boundary(self, cell: Cell) -> bool:
        x, y = cell
        return not self.in_bounds(cell) or self.rows[y][x] == "#"

    def is_drivable_position(self, point: WorldPoint) -> bool:
        """Check whether a world point is on the road."""
        return self.is_walkable((floor(point[0]), floor(point[1])))

    def collision_kind(self, point: WorldPoint, radius: float) -> str | None:
        """Return 'collision' for an obstacle or 'off_road' for a boundary.

        The vehicle is a circle. Each nearby blocked cell is an axis-aligned
        unit square; checking the closest point on that square catches contact
        even when the vehicle center remains on a road cell.
        """
        if radius < 0:
            raise ValueError("Vehicle radius cannot be negative")
        x, y = point
        off_road = False
        for row in range(floor(y - radius), floor(y + radius) + 1):
            for col in range(floor(x - radius), floor(x + radius) + 1):
                cell = (col, row)
                if self.is_walkable(cell):
                    continue
                nearest_x = min(max(x, col), col + 1)
                nearest_y = min(max(y, row), row + 1)
                if (x - nearest_x) ** 2 + (y - nearest_y) ** 2 > radius ** 2:
                    continue
                if self.is_obstacle(cell):
                    return "collision"
                off_road = True
        return "off_road" if off_road else None

    def neighbors(self, cell: Cell) -> tuple[Cell, ...]:
        """Walkable four-directional neighbors in stable order."""
        x, y = cell
        candidates = ((x, y + 1), (x + 1, y), (x, y - 1), (x - 1, y))
        return tuple(p for p in candidates if self.is_walkable(p))

    @staticmethod
    def cell_center(cell: Cell) -> WorldPoint:
        """Convert grid cell to world-coordinate waypoint."""
        return cell[0] + 0.5, cell[1] + 0.5

    def render_ascii(self, path: list[Cell] | None = None) -> str:
        """Display roads and a route now; Pygame visualization comes later."""
        canvas = [list(row) for row in self.rows]
        for x, y in path or []:
            if not self.is_walkable((x, y)):
                raise ValueError(f"Blocked path cell: {(x, y)}")
            canvas[y][x] = "*"
        sx, sy = self.start
        gx, gy = self.destination
        canvas[sy][sx] = "S"
        canvas[gy][gx] = "G"
        return "\n".join("".join(row) for row in canvas)


DEFAULT_MAP = DeliveryMap(DEFAULT_ROADS, (3, 3), (16, 10))
