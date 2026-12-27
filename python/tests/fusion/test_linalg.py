import pytest

from sdcar.fusion.linalg import identity, inverse, matmul, matvec, transpose


def close(a, b, tol=1e-9):
    pairs = zip(a, b, strict=True)
    return all(
        abs(x - y) < tol for ra, rb in pairs for x, y in zip(ra, rb, strict=True)
    )


def test_inverse_round_trip():
    a = [[4, 7, 2], [3, 6, 1], [2, 5, 3]]
    assert close(matmul(a, inverse(a)), identity(3))


def test_inverse_needs_pivoting():
    # A zero on the diagonal: naive elimination without pivoting fails here.
    a = [[0, 1], [1, 0]]
    assert close(inverse(a), [[0, 1], [1, 0]])


def test_singular_matrix_is_rejected():
    with pytest.raises(ValueError):
        inverse([[1, 2], [2, 4]])
    with pytest.raises(ValueError):
        inverse([[1, 2, 3]])


def test_shapes():
    a = [[1, 2, 3], [4, 5, 6]]
    assert transpose(a) == [[1, 4], [2, 5], [3, 6]]
    assert matvec(a, [1, 0, 1]) == [4, 10]
    with pytest.raises(ValueError):
        matmul(a, a)
