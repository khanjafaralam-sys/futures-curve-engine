"""Rolling PCA of yield changes and factor-neutral butterfly weights."""
from __future__ import annotations

import numpy as np
import pandas as pd


def loadings(changes: np.ndarray, k: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Covariance PCA. Returns (tenor x k loadings, variance share). Signs are fixed
    so level is positive, slope rises with maturity and curvature is positive in the belly."""
    c = np.cov(changes, rowvar=False)
    val, vec = np.linalg.eigh(c)
    order = np.argsort(val)[::-1]
    val, vec = val[order], vec[:, order[:k]]
    n = vec.shape[0]
    ref = [np.ones(n), np.linspace(-1, 1, n), -np.abs(np.linspace(-1, 1, n)) + 0.5]
    for j in range(k):
        if vec[:, j] @ ref[j] < 0:
            vec[:, j] *= -1
    return vec, val / val.sum()


def neutral_wings(load: np.ndarray, s: int, b: int, l: int) -> tuple[float, float]:
    """DV01 weights (ws, wl) so that belly - ws*short - wl*long has no PC1 or PC2 exposure."""
    a = np.array([[load[s, 0], load[l, 0]], [load[s, 1], load[l, 1]]])
    ws, wl = np.linalg.solve(a, np.array([load[b, 0], load[b, 1]]))
    return float(ws), float(wl)


def rolling_loadings(y: pd.DataFrame, window: int = 750, refit: int = 21):
    """Loadings usable at the close of each day: estimated only from data up to that day."""
    dy = y.diff().to_numpy()
    n, m = dy.shape
    out = np.full((n, m, 3), np.nan)
    share = np.full((n, 3), np.nan)
    for t in range(window, n, refit):
        v, s = loadings(dy[t - window + 1:t + 1])
        out[t:t + refit] = v
        share[t:t + refit] = s[:3]
    return out, share
