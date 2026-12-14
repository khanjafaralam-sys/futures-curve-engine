"""SOFR futures strip: forward curve, discount factors, implied Fed path, rich/cheap."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

# federalreserve.gov FOMC calendar, read 2026-12-15. Decision days; 2027-28 dates are tentative.
FOMC = [dt.date(2026, 12, 9), dt.date(2027, 1, 27), dt.date(2027, 3, 17), dt.date(2027, 4, 28), dt.date(2027, 6, 9),
        dt.date(2027, 7, 28), dt.date(2027, 9, 15), dt.date(2027, 10, 27), dt.date(2027, 11, 17),
        dt.date(2028, 1, 26)]


def overnight_rate(fixings: pd.Series, today: dt.date) -> float:
    """Average fixing since the last FOMC decision took effect, so old policy rates never leak in."""
    last = max((m for m in FOMC if m < today), default=None)
    if last is None or today > FOMC[-1]:
        raise ValueError("update the FOMC dates in fce/curve.py")
    recent = fixings[fixings.index.date > last].iloc[-5:]
    if recent.empty:
        raise ValueError("no fixing since the last FOMC decision yet, try again tomorrow")
    return float(recent.mean())


def imm(year: int, month: int) -> dt.date:
    """Third Wednesday of the month."""
    d = dt.date(year, month, 1)
    return d + dt.timedelta(days=(2 - d.weekday()) % 7 + 14)


def build_strip(raw: pd.DataFrame, today: dt.date, sigma_bp: float,
                min_volume: float = 1000.0) -> pd.DataFrame:
    """Reference quarters, convexity adjustment and forward rates.

    Contracts already in their reference quarter are dropped (mostly fixed), and so
    are contracts with stale prices or almost no volume.
    """
    d = raw.copy()
    d["start"] = [imm(y, m) for y, m in zip(d.year, d.month)]
    d["end"] = [imm(y + (m == 12), m % 12 + 3) for y, m in zip(d.year, d.month)]
    last = pd.to_datetime(d["asof"]).max().date()
    fresh = pd.to_datetime(d["asof"]).dt.date == last
    d = d[(d.start >= today) & fresh & (d.volume >= min_volume)].reset_index(drop=True)
    t1 = np.array([(s - today).days / 365 for s in d.start])
    t2 = np.array([(e - today).days / 365 for e in d.end])
    d["t1"], d["t2"] = t1, t2
    d["futures_rate"] = 100 - d.price
    # Ho-Lee: futures rate exceeds the forward by about half sigma^2 * T1 * T2.
    d["convexity_bp"] = 0.5 * (sigma_bp / 1e4) ** 2 * t1 * t2 * 1e4
    d["forward"] = d.futures_rate - d.convexity_bp / 100
    return d


def discount_factors(strip: pd.DataFrame, overnight: float, today: dt.date) -> pd.Series:
    """Chain the forwards into discount factors, with the overnight rate up to the first quarter."""
    days = (strip.start.iloc[0] - today).days
    df = {strip.start.iloc[0]: 1 / (1 + overnight / 100 * days / 360)}
    for r in strip.itertuples():
        assert r.start in df, "gap in the strip"
        df[r.end] = df[r.start] / (1 + r.forward / 100 * (r.end - r.start).days / 360)
    return pd.Series(df)


def par_swap(dfs: pd.Series, today: dt.date, years: int) -> float:
    """Annual-pay par OIS rate (percent) by log-linear interpolation of discount factors."""
    x = np.array([0.0] + [(d - today).days for d in dfs.index])
    ly = np.concatenate([[0.0], np.log(dfs.to_numpy())])
    pay = [0] + [round(365.25 * k) for k in range(1, years + 1)]
    if pay[-1] > x[-1]:
        return float("nan")
    df = np.exp(np.interp(pay, x, ly))
    ann = sum(df[k] * (pay[k] - pay[k - 1]) / 360 for k in range(1, years + 1))
    return float((1 - df[-1]) / ann * 100)


def fed_path(strip: pd.DataFrame, overnight: float, today: dt.date, lam: float = 0.02) -> pd.DataFrame:
    """Implied step at each FOMC date.

    Quarterly contracts cannot pin down every meeting, so this is a regularised fit:
    it picks the smoothest set of steps that reprices the contracts.
    """
    meet = [m for m in FOMC if m >= today]
    use = strip[strip.end <= meet[-1]]
    eff = [m + dt.timedelta(days=1) for m in meet]
    a = np.zeros((len(use), len(meet)))
    for i, r in enumerate(use.itertuples()):
        n = (r.end - r.start).days
        for j, e in enumerate(eff):
            a[i, j] = np.clip((r.end - e).days, 0, n) / n
    # Compounding: turn the quarterly rate into the average overnight rate.
    n = np.array([(r.end - r.start).days for r in use.itertuples()])
    avg = 360 * ((1 + use.forward.to_numpy() / 100 * n / 360) ** (1 / n) - 1) * 100
    b = avg - overnight
    k = len(meet)
    diff = np.diff(np.eye(k), axis=0)
    lhs = np.vstack([a, lam * diff, lam * 0.2 * np.eye(k)])
    rhs = np.concatenate([b, np.zeros(2 * k - 1)])
    step = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    fit = a @ step
    out = pd.DataFrame(dict(meeting=meet, step_bp=step * 100, rate=overnight + np.cumsum(step)))
    out.attrs["max_error_bp"] = float(np.abs(fit - b).max() * 100)
    return out


def rich_cheap(strip: pd.DataFrame, half: int = 3) -> pd.DataFrame:
    """Residual of each contract against a local cubic fitted to its neighbours only.

    Positive residual_bp: the rate is above its neighbours, so the contract is cheap.
    """
    f = strip.forward.to_numpy()
    n = len(f)
    res = np.full(n, np.nan)
    for i in range(half, n - half):        # ends would be extrapolation, so leave them out
        idx = [j for j in range(i - half, i + half + 1) if j != i]
        c = np.polyfit(np.array(idx) - i, f[idx], 3)
        res[i] = (f[i] - c[-1]) * 100
    fly = np.full(n, np.nan)
    fly[1:-1] = (2 * f[1:-1] - f[:-2] - f[2:]) * 100
    return strip.assign(residual_bp=res, fly_bp=fly)
