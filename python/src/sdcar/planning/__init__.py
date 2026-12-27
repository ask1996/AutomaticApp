"""Path planning: A* on an occupancy grid, smoothing and a speed profile.

The pipeline goes grid -> :func:`astar` -> :func:`shortcut` and
:func:`smooth` -> :func:`speed_profile`, and the result can be handed to a
controller in ``sdcar.control``. ``python/examples/plan_and_track.py``
runs all of it end to end.
"""
