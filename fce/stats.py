"""Performance statistics, including corrections for having tried many strategies."""
from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.stats import kurtosis, norm, skew

ANN = np.sqrt(252)


def sharpe(x) -> float:
    x = np.asarray(x, float)
    s = x.std(ddof=1)
    return float(x.mean() / s * ANN) if s > 0 else 0.0


def max_drawdown(x) -> float:
    e = np.concatenate([[0.0], np.cumsum(x)])
    return float((np.maximum.accumulate(e) - e).max())


def bootstrap_sharpe(x, block: int = 21, n: int = 5000, seed: int = 7) -> tuple[float, float]:
    """95% interval from a circular block bootstrap, which keeps short-range dependence."""
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    T = len(x)
    k = int(np.ceil(T / block))
    out = np.empty(n)
    for i in range(n):
        st = rng.integers(0, T, k)
        idx = ((st[:, None] + np.arange(block)) % T).ravel()[:T]
        out[i] = sharpe(x[idx])
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def psr(x, sr_star: float = 0.0) -> float:
    """Probability that the true Sharpe exceeds sr_star (both annualised).
    Bailey and Lopez de Prado (2012), allowing for skew and fat tails."""
    x = np.asarray(x, float)
    sr, ss = sharpe(x) / ANN, sr_star / ANN
    g3, g4 = skew(x), kurtosis(x, fisher=False)
    den = np.sqrt(max(1e-12, 1 - g3 * sr + (g4 - 1) / 4 * sr ** 2))
    return float(norm.cdf((sr - ss) * np.sqrt(len(x) - 1) / den))


def expected_max_sharpe(trial_sharpes, n_trials: int | None = None) -> float:
    """Best annualised Sharpe expected from pure luck across the trials."""
    v = np.std(trial_sharpes, ddof=1)
    n = n_trials or len(trial_sharpes)
    g = 0.5772156649
    return float(v * ((1 - g) * norm.ppf(1 - 1 / n) + g * norm.ppf(1 - 1 / (n * np.e))))


def deflated_sharpe(x, trial_sharpes) -> tuple[float, float]:
    hurdle = expected_max_sharpe(trial_sharpes)
    return psr(x, hurdle), hurdle


def pbo(trials: np.ndarray, blocks: int = 16) -> float:
    """Probability of backtest overfitting by combinatorially symmetric cross-validation.
    Share of splits where the in-sample winner lands in the bottom half out of sample."""
    T = trials.shape[0] // blocks * blocks
    b = trials[-T:].reshape(blocks, -1, trials.shape[1])
    s1, s2, n = b.sum(1), (b ** 2).sum(1), b.shape[1]

    def sr(idx):
        m = n * len(idx)
        mu = s1[idx].sum(0) / m
        sd = np.sqrt(np.maximum(s2[idx].sum(0) / m - mu ** 2, 1e-18))
        return np.where(sd > 1e-8, mu / sd, 0.0)

    bad, tot = 0, 0
    allb = set(range(blocks))
    for c in combinations(range(blocks), blocks // 2):
        ins, out = sr(list(c)), sr(list(allb - set(c)))
        w = int(np.argmax(ins))
        rank = (np.sum(out < out[w]) + 0.5 * np.sum(out == out[w])) / len(out)
        bad += rank <= 0.5
        tot += 1
    return bad / tot
