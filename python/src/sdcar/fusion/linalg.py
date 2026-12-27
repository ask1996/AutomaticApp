"""The handful of matrix operations the filters need, in plain Python.

Matrices are lists of rows. The filters here are 2x2 to 4x4, where plain
lists are fast enough and keep the package free of dependencies. Anything
bigger (SLAM, many tracked objects) should use numpy instead.
"""

from __future__ import annotations

from collections.abc import Sequence

Matrix = list[list[float]]
Vector = list[float]


def zeros(rows: int, cols: int) -> Matrix:
    return [[0.0] * cols for _ in range(rows)]


def identity(n: int) -> Matrix:
    m = zeros(n, n)
    for i in range(n):
        m[i][i] = 1.0
    return m


def diag(values: Sequence[float]) -> Matrix:
    m = zeros(len(values), len(values))
    for i, v in enumerate(values):
        m[i][i] = float(v)
    return m


def transpose(a: Matrix) -> Matrix:
    return [list(col) for col in zip(*a, strict=True)]


def matmul(a: Matrix, b: Matrix) -> Matrix:
    if len(a[0]) != len(b):
        raise ValueError(
            f"cannot multiply {len(a)}x{len(a[0])} by {len(b)}x{len(b[0])}"
        )
    bt = transpose(b)
    return [
        [sum(x * y for x, y in zip(row, col, strict=True)) for col in bt] for row in a
    ]


def matvec(a: Matrix, v: Sequence[float]) -> Vector:
    return [sum(x * y for x, y in zip(row, v, strict=True)) for row in a]


def add(a: Matrix, b: Matrix) -> Matrix:
    return [
        [x + y for x, y in zip(ra, rb, strict=True)]
        for ra, rb in zip(a, b, strict=True)
    ]


def sub(a: Matrix, b: Matrix) -> Matrix:
    return [
        [x - y for x, y in zip(ra, rb, strict=True)]
        for ra, rb in zip(a, b, strict=True)
    ]


def symmetrize(a: Matrix) -> Matrix:
    """(A + A^T) / 2. Rounding slowly makes a covariance unsymmetric; this undoes it."""
    n = len(a)
    return [[(a[i][j] + a[j][i]) / 2 for j in range(n)] for i in range(n)]


def inverse(a: Matrix) -> Matrix:
    """Gauss-Jordan elimination with partial pivoting."""
    n = len(a)
    if any(len(row) != n for row in a):
        raise ValueError("only square matrices have an inverse")
    m = [list(map(float, row)) + e for row, e in zip(a, identity(n), strict=True)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-12:
            raise ValueError("matrix is singular")
        m[col], m[pivot] = m[pivot], m[col]
        p = m[col][col]
        m[col] = [x / p for x in m[col]]
        for r in range(n):
            if r != col and m[r][col] != 0:
                f = m[r][col]
                m[r] = [x - f * y for x, y in zip(m[r], m[col], strict=True)]
    return [row[n:] for row in m]
