"""Small dense linear algebra on plain lists.

Sums are written as explicit loops: the built-in ``sum`` changed its float
rounding in Python 3.12, and the benchmark has to give the same digits on
every supported version.
"""
from __future__ import annotations

from typing import List, Sequence

Matrix = List[List[float]]


def identity(n: int, scale: float = 1.0) -> Matrix:
    return [[scale if i == j else 0.0 for j in range(n)] for i in range(n)]


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    total = 0.0
    for x, y in zip(a, b):
        total += x * y
    return total


def mat_vec(a: Matrix, x: Sequence[float]) -> List[float]:
    return [dot(row, x) for row in a]


def inverse(a: Matrix) -> Matrix:
    """Gauss-Jordan inverse with partial pivoting; raises ValueError if singular."""
    n = len(a)
    aug = [list(row) + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            raise ValueError("matrix is singular")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        divisor = aug[col][col]
        pivot_row = [value / divisor for value in aug[col]]
        aug[col] = pivot_row
        for row in range(n):
            factor = aug[row][col]
            if row != col and factor:
                aug[row] = [value - factor * p for value, p in zip(aug[row], pivot_row)]
    return [row[n:] for row in aug]
