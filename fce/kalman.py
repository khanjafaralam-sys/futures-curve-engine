"""Kalman filter regression with random-walk coefficients."""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def filter_betas(y: np.ndarray, x: np.ndarray, q_beta: float = 1e-6, q_alpha: float = 1e-5,
                 r: float = 1e-3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """y_t = alpha_t + b1_t*x1_t + b2_t*x2_t + noise.

    Returns filtered states, one-step innovations and innovation variances.
    State t uses observations up to and including t, never later ones.
    """
    n = y.shape[0]
    s = np.array([0.0, 0.5, 0.5])
    p = np.diag(np.array([1.0, 0.25, 0.25]))
    q = np.diag(np.array([q_alpha, q_beta, q_beta]))
    states, innov, var = np.empty((n, 3)), np.empty(n), np.empty(n)
    for t in range(n):
        p = p + q
        h = np.array([1.0, x[t, 0], x[t, 1]])
        e = y[t] - h @ s
        ph = p @ h
        f = h @ ph + r
        k = ph / f
        s = s + k * e
        p = p - np.outer(k, ph)
        p = 0.5 * (p + p.T)
        states[t], innov[t], var[t] = s, e, f
    return states, innov, var
