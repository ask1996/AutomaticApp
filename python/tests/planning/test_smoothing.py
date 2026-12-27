import math

import pytest

from sdcar.control.path import Path
from sdcar.planning.astar import astar
from sdcar.planning.grid import OccupancyGrid
from sdcar.planning.smoothing import resample, shortcut, smooth
from sdcar.planning.speed_profile import speed_profile, travel_time


def wall_world():
    grid = OccupancyGrid.empty(40, 60, resolution=0.5)
    grid.add_rect(10, 0, 12, 14)  # a wall from the bottom
    grid.add_rect(20, 6, 22, 20)  # and one from the top
    return grid


def planned():
    """Plan with a 2 m margin; return that grid, a 1 m safety grid and the cells.

    Planning with more margin than the safety check leaves the smoother
    room to round corners. With equal margins the path hugs the obstacles
    and every corner point is pinned in place.
    """
    grid = wall_world()
    plan = grid.inflate(2.0)
    result = astar(plan, plan.to_cell(2, 2), plan.to_cell(28, 18))
    assert result.found
    return plan, grid.inflate(1.0), [plan.to_world(c) for c in result.cells]


def test_shortcut_keeps_the_path_clear_and_shorter():
    grid, _, raw = planned()
    short = shortcut(grid, raw)
    assert len(short) < len(raw) / 3
    assert short[0] == raw[0] and short[-1] == raw[-1]
    for a, b in zip(short, short[1:], strict=False):
        assert grid.segment_is_free(a, b)
    assert Path(short).length <= Path(raw).length


def test_smoothing_lowers_peak_curvature_and_stays_free():
    plan, safe, raw = planned()
    dense = resample(shortcut(plan, raw), 0.5)
    smoothed = smooth(dense, safe)
    assert smoothed[0] == dense[0] and smoothed[-1] == dense[-1]
    assert all(safe.is_free(safe.to_cell(*p)) for p in smoothed)
    before = max(abs(k) for k in Path(dense).curvature())
    after = max(abs(k) for k in Path(smoothed).curvature())
    assert after < before / 3


def test_resample_spacing():
    pts = resample([(0, 0), (10, 0)], 1.0)
    assert len(pts) == 11
    with pytest.raises(ValueError):
        resample(pts, 0)


def test_speed_profile_respects_all_limits():
    radius = 20.0
    # straight, quarter circle, straight
    pts = [(float(x), 0.0) for x in range(-30, 0)]
    pts += [
        (
            radius * math.sin(a / 40 * math.pi / 2),
            radius - radius * math.cos(a / 40 * math.pi / 2),
        )
        for a in range(0, 41)
    ]
    pts += [(radius, radius + float(y)) for y in range(1, 31)]
    path = Path(pts)
    k = path.curvature()
    v = speed_profile(
        path.s, k, max_speed=15, max_lateral_accel=2, max_accel=1.5, max_decel=3
    )
    assert v[0] == 0 and v[-1] == 0
    corner = math.sqrt(2 * radius)  # sqrt(a_lat * r)
    for vi, ki in zip(v, k, strict=True):
        assert vi <= 15 + 1e-9
        assert vi * vi * abs(ki) <= 2 + 1e-6
    for i in range(1, len(v)):
        ds = path.s[i] - path.s[i - 1]
        assert v[i] ** 2 - v[i - 1] ** 2 <= 2 * 1.5 * ds + 1e-9
        assert v[i - 1] ** 2 - v[i] ** 2 <= 2 * 3 * ds + 1e-9
    assert max(v) > corner  # it does speed up on the straights
    assert travel_time(path.s, v) < math.inf


def test_speed_profile_input_checks():
    with pytest.raises(ValueError):
        speed_profile([0, 1], [0], max_speed=5)
    with pytest.raises(ValueError):
        speed_profile([0, 1], [0, 0], max_speed=0)
