"""Bradley-Terry model fitted to paired comparisons between arms.

``P(i beats j) = 1 / (1 + exp(-(s_i - s_j)))``

The skills ``s`` maximise the log-likelihood with a Gaussian penalty,

``sum_ij w_ij * log P(i beats j) - (ridge / 2) * sum_i s_i ** 2``

where ``w_ij`` is the (possibly fractional) number of times ``i`` beat ``j``.
The penalty makes the objective strictly concave, so the maximiser is unique,
finite even when one arm won every comparison, and sums to zero.
"""
from __future__ import annotations

import math
from typing import Dict, Mapping, Sequence

from .linalg import dot, inverse, mat_vec

Wins = Dict[str, Dict[str, float]]


def win_probability(skill_a: float, skill_b: float) -> float:
    z = skill_a - skill_b
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    return math.exp(z) / (1.0 + math.exp(z))


def _log_sigmoid(z: float) -> float:
    return -math.log1p(math.exp(-z)) if z >= 0 else z - math.log1p(math.exp(z))


def fit_skills(arms: Sequence[str], wins: Mapping[str, Mapping[str, float]],
               ridge: float = 1.0, tolerance: float = 1e-9, max_iterations: int = 100) -> Dict[str, float]:
    """Return the penalised maximum-likelihood skill of every arm (damped Newton)."""
    if ridge <= 0:
        raise ValueError("ridge must be positive")
    n = len(arms)
    w = [[float(wins.get(a, {}).get(b, 0.0)) if a != b else 0.0 for b in arms] for a in arms]
    s = [0.0] * n

    def objective(values: Sequence[float]) -> float:
        total = 0.0
        for i in range(n):
            for j in range(n):
                if w[i][j]:
                    total += w[i][j] * _log_sigmoid(values[i] - values[j])
        return total - 0.5 * ridge * dot(values, values)

    current = objective(s)
    for _ in range(max_iterations):
        gradient = [-ridge * value for value in s]
        curvature = [[ridge if i == j else 0.0 for j in range(n)] for i in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                games = w[i][j] + w[j][i]
                if not games:
                    continue
                p = win_probability(s[i], s[j])
                surplus = w[i][j] - games * p
                gradient[i] += surplus
                gradient[j] -= surplus
                h = games * p * (1.0 - p)
                curvature[i][i] += h
                curvature[j][j] += h
                curvature[i][j] -= h
                curvature[j][i] -= h
        if max((abs(g) for g in gradient), default=0.0) < tolerance:
            break
        step = mat_vec(inverse(curvature), gradient)
        scale = 1.0
        while scale > 1e-10:
            candidate = [value + scale * d for value, d in zip(s, step)]
            value = objective(candidate)
            if value >= current:
                break
            scale *= 0.5
        else:
            break
        s, current = candidate, value
    return dict(zip(arms, s))
