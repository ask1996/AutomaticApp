"""Minimum-cost matching between tracks and detections."""

from __future__ import annotations

import numpy as np


def hungarian(cost: np.ndarray) -> list[tuple[int, int]]:
    """Optimal assignment for a rectangular cost matrix, O(n^2 m).

    Shortest augmenting paths with dual variables (Jonker and Volgenant's
    form of the Hungarian method). Returns (row, column) pairs; every row
    or every column is used, whichever is fewer.
    """
    cost = np.asarray(cost, dtype=float)
    if cost.size == 0:
        return []
    if not np.isfinite(cost).all():
        raise ValueError("costs must be finite; use a large number instead")
    transposed = cost.shape[0] > cost.shape[1]
    if transposed:
        cost = cost.T
    n, m = cost.shape
    u, v = np.zeros(n + 1), np.zeros(m + 1)
    match = np.zeros(m + 1, dtype=int)  # row matched to each column, 1-based
    for i in range(1, n + 1):
        match[0] = i
        column = 0
        shortest = np.full(m + 1, np.inf)
        came_from = np.zeros(m + 1, dtype=int)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[column] = True
            row = match[column]
            reduced = cost[row - 1] - u[row] - v[1:]
            free = ~used[1:]
            better = free & (reduced < shortest[1:])
            shortest[1:][better] = reduced[better]
            came_from[1:][better] = column
            candidates = np.where(free, shortest[1:], np.inf)
            nxt = int(candidates.argmin()) + 1
            delta = candidates[nxt - 1]
            u[match[used]] += delta
            v[used] -= delta
            shortest[1:][free] -= delta
            column = nxt
            if match[column] == 0:
                break
        while column:
            previous = came_from[column]
            match[column] = match[previous]
            column = previous
    pairs = [(int(match[j]) - 1, j - 1) for j in range(1, m + 1) if match[j]]
    if transposed:
        pairs = [(j, i) for i, j in pairs]
    return sorted(pairs)


def gated_assignment(
    cost: np.ndarray, gate: float
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Match under a cost limit.

    Returns matches, unmatched rows and unmatched columns. Pairs above the
    gate are priced so high that the solver only uses them when it must,
    and are then thrown away.
    """
    rows, cols = cost.shape
    if rows == 0 or cols == 0:
        return [], list(range(rows)), list(range(cols))
    allowed = np.isfinite(cost) & (cost <= gate)
    priced = np.where(allowed, cost, gate * (min(rows, cols) + 1) + 1.0)
    matches = [(r, c) for r, c in hungarian(priced) if allowed[r, c]]
    used_rows = {r for r, _ in matches}
    used_cols = {c for _, c in matches}
    return (
        matches,
        [r for r in range(rows) if r not in used_rows],
        [c for c in range(cols) if c not in used_cols],
    )
