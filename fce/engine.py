"""Butterfly backtest: frozen-weight trades, next-close execution, per-leg costs."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

# Contract assumptions: tick value ($), DV01 per contract ($/bp), fee per side ($).
# DV01s are round numbers for typical cheapest-to-deliver bonds, not live values.
CONTRACTS = {
    2: dict(sym="ZT", tick=7.8125, dv01=38.0, fee=0.85),
    5: dict(sym="ZF", tick=7.8125, dv01=42.0, fee=0.85),
    10: dict(sym="ZN", tick=15.625, dv01=64.0, fee=0.85),
    30: dict(sym="ZB", tick=31.25, dv01=115.0, fee=0.85),
}


def leg_cost_bp(tenor: int) -> float:
    """Cost of trading one unit of DV01 in this leg once: half a tick plus fees, in bp."""
    c = CONTRACTS[tenor]
    return (0.5 * c["tick"] + c["fee"]) / c["dv01"]


@dataclass(frozen=True)
class Config:
    lookback: int
    entry: float
    exit: float
    use_filter: bool = True
    max_hold: int = 60


@njit(cache=True)
def _stats(y, w, t, look):
    """z-score, daily vol and AR(1) half-life of the fly over the window ending at t."""
    m = 0.0
    s = np.empty(look)
    for i in range(look):
        k = t - look + 1 + i
        s[i] = (y[k, 1] - w[0] * y[k, 0] - w[1] * y[k, 2]) * 100
        m += s[i]
    m /= look
    var = 0.0
    sxy = sxx = 0.0
    dv = 0.0
    for i in range(look):
        var += (s[i] - m) ** 2
        if i:
            sxy += (s[i] - m) * (s[i - 1] - m)
            sxx += (s[i - 1] - m) ** 2
            dv += (s[i] - s[i - 1]) ** 2
    sd = np.sqrt(var / (look - 1))
    phi = sxy / sxx if sxx > 0 else 1.0
    if phi >= 1:
        hl = np.inf
    elif phi <= 0:
        hl = 0.0
    else:
        hl = -np.log(2) / np.log(phi)
    z = (s[-1] - m) / sd if sd > 1e-9 else 0.0
    return z, np.sqrt(dv / (look - 1)), hl


@njit(cache=True)
def run_fly(y, wings, pnl, cost, look, entry, exit_, use_filter, max_hold, start):
    """Simulate one fly.

    y      [T,3] yields (short, belly, long); wings [T,2] weights known at each close
    pnl    [T,3] bp per unit DV01 earned over the day ending at T
    cost   [3]   bp per unit DV01 traded
    Position decided at close t is traded at close t+1 and earns from t+2.
    Returns gross, cost, position (belly DV01 units, 1 = one unit of daily vol), leg risk.
    """
    T = y.shape[0]
    gross, costs = np.zeros(T), np.zeros(T)
    legs = np.zeros((T, 3))            # held over the day ending at t+1, set at close t
    cur = np.zeros(3)                  # live legs
    pend = np.zeros(3)                 # legs to be live after the next close
    side, held, armed = 0, 0, True
    w = np.zeros(2)
    n_trades = 0
    zs = np.full(T, np.nan)
    for t in range(start, T):
        # 1. earn on what was held overnight
        for j in range(3):
            gross[t] += cur[j] * pnl[t, j]
            costs[t] += abs(cur[j]) * cost[j] / 63.0       # quarterly roll, spread out
        # 2. execute yesterday's decision at today's close
        for j in range(3):
            costs[t] += abs(pend[j] - cur[j]) * cost[j]
            cur[j] = pend[j]
        legs[t] = cur
        # 3. decide, using data up to and including today
        if np.isnan(wings[t, 0]):
            continue
        ww = w if side != 0 else wings[t]
        z, vol, hl = _stats(y, ww, t, look)
        zs[t] = z
        if side != 0:
            held += 1
            if side * z <= exit_ or held >= max_hold:
                armed = side * z <= exit_
                side = 0
                pend[:] = 0
        else:
            if abs(z) < entry:
                armed = True
            ok = (not use_filter) or (1.0 <= hl <= look / 4)
            if armed and abs(z) >= entry and ok and vol > 1e-6:
                side = 1 if z > 0 else -1     # z > 0: belly yield high = belly cheap = buy
                w = wings[t].copy()
                size = side / vol
                pend[0], pend[1], pend[2] = -size * w[0], size, -size * w[1]
                held = 0
                n_trades += 1
    return gross, costs, legs, zs, n_trades
