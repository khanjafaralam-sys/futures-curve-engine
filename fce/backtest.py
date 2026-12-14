"""Runs the protocol in docs/PROTOCOL.md end to end."""
from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd

from . import bonds, engine, kalman, pca, stats
from .data import TENORS, load_funding, load_treasury

START = "2006-02-09"
FLIES = [(2, 5, 10), (2, 5, 30), (2, 10, 30), (5, 10, 30)]
METHODS = ["static", "pca", "kalman"]
GRID = [engine.Config(l, e, x) for l, e, x in product((60, 120, 250), (1.5, 2.0, 2.5), (0.0, 0.5))]
UNIT = 10_000.0          # dollars of daily volatility targeted by each open fly
PCA_WINDOW, REFIT = 750, 21
FIRST = PCA_WINDOW + 1   # same first trading day for every method
STRESS = {"Taper tantrum 2013": ("2013-05-01", "2013-09-30"),
          "Covid crash 2020": ("2020-02-15", "2020-04-30"),
          "Hiking cycle 2022": ("2022-01-01", "2022-12-31"),
          "SVB week 2023": ("2023-03-06", "2023-03-31"),
          "Term premium selloff 2023": ("2023-08-01", "2023-10-31")}


def name(f) -> str:
    return "-".join(f"{t}" for t in f) + "y"


def prepare(yields: pd.DataFrame, funding: pd.Series) -> dict:
    """Everything the engine needs. Each row only uses data up to its own date."""
    y = yields[[float(t) for t in TENORS]]
    cols = [2.0, 5.0, 10.0, 30.0]
    low = [1.0, 3.0, 7.0, 20.0]
    lower = pd.DataFrame(yields[low].to_numpy(), index=y.index, columns=cols)
    lower.attrs["gap"] = np.array(cols) - np.array(low)
    parts = bonds.unit_pnl(y[cols], funding, lower)
    load, share = pca.rolling_loadings(y, PCA_WINDOW, REFIT)
    wings = {}
    ya = y.to_numpy()
    for f in FLIES:
        i = [TENORS.index(t) for t in f]
        w = np.full((len(y), 2), np.nan)
        for t in range(PCA_WINDOW, len(y)):
            w[t] = pca.neutral_wings(load[t], *i)
        st, _, _ = kalman.filter_betas(ya[:, i[1]].copy(), ya[:, [i[0], i[2]]].copy())
        wings[f] = {"static": np.full((len(y), 2), 0.5), "pca": w, "kalman": st[:, 1:].copy()}
    return dict(y=y, pnl=parts, load=load, share=share, wings=wings)


def run_one(p: dict, fly, method: str, cfg: engine.Config, cost_mult: float = 1.0) -> dict:
    cols = [float(t) for t in fly]
    cost = np.array([engine.leg_cost_bp(t) for t in fly]) * cost_mult
    g, c, legs, z, n = engine.run_fly(
        p["y"][cols].to_numpy().copy(), p["wings"][fly][method], np.nan_to_num(p["pnl"]["total"][cols].to_numpy()),
        cost, cfg.lookback, cfg.entry, cfg.exit, method != "static", cfg.max_hold, FIRST)
    return dict(gross=g, cost=c, legs=legs, z=z, trades=n, unit_cost=cost)


def run_grid(p: dict, cost_mult: float = 1.0) -> dict:
    """Every method and configuration, summed over the four flies with equal risk."""
    return {(m, k): [run_one(p, f, m, cfg, cost_mult) for f in FLIES]
            for m in METHODS for k, cfg in enumerate(GRID)}


def net(runs: list[dict]) -> np.ndarray:
    return sum(r["gross"] - r["cost"] for r in runs)


def walk_forward(index: pd.DatetimeIndex, runs: dict, method: str, years: int = 3) -> dict:
    """Pick a configuration each January on the trailing window, then trade it for a year."""
    nets = {k: net(runs[method, k]) for k in range(len(GRID))}
    T = len(index)
    gross, cost = np.zeros(T), np.zeros(T)
    legs = np.zeros((T, len(FLIES), 3))
    chosen, prev = {}, None
    first_year = index[FIRST].year + years
    for yr in range(first_year, index[-1].year + 1):
        te = np.flatnonzero(index.year == yr)
        tr = np.flatnonzero((index < index[te[0]]) & (index >= index[te[0]] - pd.DateOffset(years=years)))
        tr = tr[tr >= FIRST]
        k = max(nets, key=lambda j: stats.sharpe(nets[j][tr]))
        chosen[yr] = k
        for i, r in enumerate(runs[method, k]):
            gross[te] += r["gross"][te]
            cost[te] += r["cost"][te]
            legs[te, i] = r["legs"][te]
            if prev is not None and prev != k:      # pay to move between the two books
                d = te[0] - 1
                cost[te[0]] += np.abs(r["legs"][d] - runs[method, prev][i]["legs"][d]) @ r["unit_cost"]
        prev = k
    oos = index.year >= first_year
    return dict(gross=gross[oos], cost=cost[oos], net=(gross - cost)[oos], legs=legs[oos],
                index=index[oos], chosen=chosen)


def summary(x: np.ndarray) -> dict:
    return dict(sharpe=stats.sharpe(x), annual=float(x.mean() * 252 * UNIT),
                vol=float(x.std(ddof=1) * np.sqrt(252) * UNIT), max_dd=stats.max_drawdown(x) * UNIT)


def load_inputs() -> tuple[pd.DataFrame, pd.Series]:
    d = load_treasury().loc[START:]
    d = d.dropna(subset=[1.0] + [float(t) for t in TENORS])
    return d, load_funding(d.index)
