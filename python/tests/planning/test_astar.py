import math

import pytest

from sdcar.planning.astar import astar, octile
from sdcar.planning.grid import OccupancyGrid

MAZE = [
    "..........",
    ".########.",
    ".#......#.",
    ".#.####.#.",
    ".#.#..#.#.",
    ".#.#.##.#.",
    ".#.#....#.",
    ".#.######.",
    ".#........",
    ".#########",
]


def test_straight_line_cost():
    grid = OccupancyGrid.empty(5, 10)
    result = astar(grid, (2, 0), (2, 9))
    assert result.cost == 9
    assert len(result.cells) == 10


def test_diagonal_cost_is_octile():
    grid = OccupancyGrid.empty(10, 10)
    result = astar(grid, (0, 0), (9, 5))
    assert result.cost == pytest.approx(octile((0, 0), (9, 5)))
    assert result.cost == pytest.approx(4 + 5 * math.sqrt(2))


def test_matches_dijkstra_on_a_maze():
    grid = OccupancyGrid.from_strings(MAZE)
    fast = astar(grid, (0, 0), (5, 4))
    exhaustive = astar(grid, (0, 0), (5, 4), weight=0)
    assert fast.found
    assert fast.cost == pytest.approx(exhaustive.cost)


def test_heuristic_saves_work_in_open_space():
    grid = OccupancyGrid.empty(30, 30)
    grid.add_rect(10, 5, 11, 25)  # one wall to go round
    start, goal = (15, 2), (15, 25)
    fast = astar(grid, start, goal)
    exhaustive = astar(grid, start, goal, weight=0)
    assert fast.found
    assert fast.cost == pytest.approx(exhaustive.cost)
    assert fast.expanded < exhaustive.expanded / 2


def test_path_only_uses_free_cells_and_valid_moves():
    grid = OccupancyGrid.from_strings(MAZE)
    result = astar(grid, (0, 0), (5, 4))
    for a, b in zip(result.cells, result.cells[1:], strict=False):
        assert grid.is_free(b)
        assert max(abs(a[0] - b[0]), abs(a[1] - b[1])) == 1


def test_no_corner_cutting():
    # The only diagonal from (0,0) to (1,1) squeezes between two blocks.
    grid = OccupancyGrid([[False, True], [True, False]])
    assert not astar(grid, (0, 0), (1, 1)).found


def test_unreachable_goal():
    grid = OccupancyGrid.from_strings(["..#..", "..#..", "..#.."])
    result = astar(grid, (0, 0), (0, 4))
    assert not result.found
    assert result.cost == math.inf


def test_blocked_start_or_goal_is_an_error():
    grid = OccupancyGrid.from_strings(["#.."])
    with pytest.raises(ValueError):
        astar(grid, (0, 0), (0, 2))
    with pytest.raises(ValueError):
        astar(grid, (0, 1), (0, 9))


def test_weighted_astar_is_bounded():
    grid = OccupancyGrid.from_strings(MAZE)
    best = astar(grid, (0, 0), (5, 4))
    greedy = astar(grid, (0, 0), (5, 4), weight=2.5)
    assert greedy.found
    assert greedy.cost <= 2.5 * best.cost


def test_inflate_grows_obstacles():
    grid = OccupancyGrid.empty(7, 7)
    grid.set_blocked([(3, 3)])
    fat = grid.inflate(1.5)
    assert fat.blocked[3][1] is False  # 2 cells away
    assert all(fat.blocked[3 + dr][3 + dc] for dr in (-1, 0, 1) for dc in (-1, 0, 1))
    assert not grid.blocked[3][2]  # original untouched


def test_world_cell_round_trip():
    grid = OccupancyGrid.empty(10, 20, resolution=0.5)
    assert grid.to_cell(*grid.to_world((3, 7))) == (3, 7)
    assert grid.to_cell(0.74, 0.26) == (0, 1)
