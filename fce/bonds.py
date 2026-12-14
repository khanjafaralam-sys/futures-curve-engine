"""Daily P&L of financed constant-maturity par bonds, per unit of DV01.

Every day we hold a new par bond, finance it overnight, and reprice it the next
day one day shorter. This captures yield moves, carry, rolldown and convexity
without the fake jumps that an unadjusted continuous futures series has on rolls.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def par_price(c, y, n):
    """Price (per 1) of an n-year semiannual bond with coupon c and yield y (decimals)."""
    d = (1 + y / 2) ** (-2 * n)
    return np.where(np.abs(y) < 1e-9, 1 + c * n, c / np.where(y == 0, 1, y) * (1 - d) + d)


def dv01(y, n):
    """Price change per 1bp for a par bond (per 1 notional)."""
    h = 1e-4
    return (par_price(y, y - h, n) - par_price(y, y + h, n)) / 2


def unit_pnl(y: pd.DataFrame, funding: pd.Series, lower: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """P&L in bp per unit DV01 earned over the day ending at each date.

    y        par yields in percent, columns are tenors in years
    lower    yield at the next shorter tenor for each column (for rolldown)
             with the tenor gaps in lower.attrs["gap"]
    """
    n = np.array(y.columns, float)
    days = y.index.to_series().diff().dt.days.to_numpy()[:, None]
    dt = days / 365.0
    c = y.shift(1).to_numpy() / 100
    slope = (y.to_numpy() - lower.to_numpy()) / lower.attrs["gap"] / 100
    y1 = y.to_numpy() / 100 - slope * dt
    dirty = par_price(c, y1, n) * (1 + y1 / 2) ** (2 * dt)
    fund = funding.shift(1).to_numpy()[:, None] / 100 * days / 360
    risk = dv01(c, n)
    total = (dirty - 1 - fund) / risk
    move = -(y.diff().to_numpy() * 100)
    mk = lambda a: pd.DataFrame(a, index=y.index, columns=y.columns)
    return {"total": mk(total), "move": mk(move), "carry": mk(total - move)}
