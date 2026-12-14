import datetime as dt

import numpy as np
import pandas as pd
import pytest

from fce import backtest as bt
from fce import bonds, curve, engine, execution, kalman, pca, stats


def fake_yields(n=1400, seed=0, kappa=None):
    """Two-factor yield curve. With kappa, the 5y and 10y points also carry a mean-reverting error."""
    r = np.random.default_rng(seed)
    ten = np.array([1, 2, 3, 5, 7, 10, 20, 30], float)
    lvl = 4 + np.cumsum(r.normal(0, 0.05, n))
    slp = np.cumsum(r.normal(0, 0.06, n))         # slope moves dominate the planted error
    x = np.log(ten) / np.log(30) - 0.5
    y = lvl[:, None] + slp[:, None] * x + x * 0.8
    if kappa:
        for j in (3, 5):
            e = np.zeros(n)
            for t in range(1, n):
                e[t] = e[t - 1] * (1 - kappa) + r.normal(0, 0.01)
            y[:, j] += e
    else:
        y += np.cumsum(r.normal(0, 0.006, (n, 8)), axis=0)
    ix = pd.bdate_range("2010-01-01", periods=n)
    return pd.DataFrame(y, index=ix, columns=ten), pd.Series(4.0, index=ix)


CFG = engine.Config(60, 1.5, 0.0)


def test_no_lookahead_in_full_pipeline():
    """Changing the future must not change any past position, weight or P&L."""
    y, f = fake_yields()
    cut = 1200
    y2 = y.copy()
    y2.iloc[cut:] += np.random.default_rng(9).normal(0, 1, y2.iloc[cut:].shape)
    a, b = bt.prepare(y, f), bt.prepare(y2, f)
    for fly in bt.FLIES:
        for m in bt.METHODS:
            np.testing.assert_array_equal(a["wings"][fly][m][:cut], b["wings"][fly][m][:cut])
            ra, rb = bt.run_one(a, fly, m, CFG), bt.run_one(b, fly, m, CFG)
            for k in ("gross", "cost", "legs"):
                np.testing.assert_array_equal(ra[k][:cut], rb[k][:cut])


def test_trade_timing_is_two_days():
    """Decide at close t, trade at close t+1, earn from t+2."""
    T, look = 200, 60
    y = np.zeros((T, 3))
    y[:, 1] = np.random.default_rng(1).normal(0, 0.01, T)
    y[150, 1] = 1.0                                       # huge signal on day 150 only
    pnl = np.ones((T, 3)) * np.array([0.0, 1.0, 0.0])
    g, c, legs, z, n = engine.run_fly(y, np.full((T, 2), 0.5), pnl, np.full(3, 0.1),
                                      look, 5.0, 0.0, False, 60, 100)
    assert n == 1 and legs[150, 1] == 0 and legs[151, 1] > 0
    assert g[151] == 0 and g[152] > 0
    assert c[151] > 0 and c[150] == 0


def test_engine_finds_planted_mean_reversion_and_not_noise():
    y, f = fake_yields(4000, seed=3, kappa=0.08)
    good = bt.run_one(bt.prepare(y, f), (2, 5, 30), "pca", CFG, 0.0)
    assert stats.sharpe(good["gross"][bt.FIRST:]) > 1.5
    srs = []
    for s in range(8):
        y, f = fake_yields(3000, seed=10 + s)
        srs.append(stats.sharpe(bt.run_one(bt.prepare(y, f), (2, 5, 30), "pca", CFG, 0.0)["gross"][bt.FIRST:]))
    assert abs(np.mean(srs)) < 0.5


def test_cost_accounting():
    T = 200
    y = np.zeros((T, 3)); y[:, 1] = np.random.default_rng(1).normal(0, 0.01, T); y[150, 1] = 1.0
    cost = np.array([0.1, 0.2, 0.3])
    _, c, legs, _, _ = engine.run_fly(y, np.full((T, 2), 0.5), np.zeros((T, 3)), cost, 60, 5.0, 0.0, False, 60, 100)
    traded = np.abs(np.diff(legs, axis=0)).sum(0) @ cost
    roll = np.abs(legs[:-1]).sum(0) @ cost / 63
    assert c.sum() == pytest.approx(traded + roll)


def test_bond_pnl_known_cases():
    ix = pd.DatetimeIndex(["2024-01-02", "2024-01-03"])
    cols = [2.0, 10.0]
    def pnl(y1, fund):
        y = pd.DataFrame([[4.0, 4.0], [y1, y1]], index=ix, columns=cols)
        low = y.copy(); low.attrs["gap"] = np.array([1.0, 3.0])
        return bonds.unit_pnl(y, pd.Series(fund, index=ix), low)
    # flat and unchanged curve: earns the yield, pays funding
    r = pnl(4.0, 0.0)["total"].iloc[1] * bonds.dv01(np.array([0.04, 0.04]), np.array(cols))
    np.testing.assert_allclose(r, (1.02 ** (2 / 365)) - 1, rtol=1e-6)
    # +10bp loses about 10bp per unit DV01 (a little less, thanks to convexity)
    r = pnl(4.1, 4.0)["total"].iloc[1]
    assert ((r < -9.7) & (r > -10.1)).all()
    assert bonds.par_price(0.05, 0.05, 7) == pytest.approx(1)


def test_pca_weights_are_neutral():
    y, _ = fake_yields()
    v, _ = pca.loadings(y[[float(t) for t in bt.TENORS]].diff().dropna().to_numpy())
    ws, wl = pca.neutral_wings(v, 0, 2, 4)
    for k in (0, 1):
        assert v[2, k] - ws * v[0, k] - wl * v[4, k] == pytest.approx(0, abs=1e-12)


def test_kalman_recovers_betas():
    r = np.random.default_rng(0)
    x = np.cumsum(r.normal(0, 0.05, (3000, 2)), axis=0)
    y = 0.3 + 0.7 * x[:, 0] + 0.2 * x[:, 1] + r.normal(0, 0.02, 3000)
    s, _, _ = kalman.filter_betas(y, x)
    np.testing.assert_allclose(s[-500:, 1:].mean(0), [0.7, 0.2], atol=0.05)


def strip(rates, today=dt.date(2026, 12, 15)):
    rows, y, m = [], 2026, 12
    for r in rates:
        rows.append(dict(contract=f"{m}/{y}", year=y, month=m, price=100 - r, volume=1e5, asof=pd.Timestamp(today)))
        y, m = y + (m == 12), m % 12 + 3
    return curve.build_strip(pd.DataFrame(rows), today, sigma_bp=0.0)


def test_curve():
    today = dt.date(2026, 12, 15)
    assert curve.imm(2026, 12) == dt.date(2026, 12, 16) and curve.imm(2027, 3) == dt.date(2027, 3, 17)
    s = strip([4.0] * 12)
    df = curve.discount_factors(s, 4.0, today)
    assert (np.diff(df) < 0).all()
    r = s.iloc[3]
    assert (df[r.start] / df[r.end] - 1) * 360 / (r.end - r.start).days * 100 == pytest.approx(4.0)
    assert curve.par_swap(df, today, 2) == pytest.approx(4.06, abs=0.03)     # quarterly 4% paid annually
    overnight = 360 * ((1 + 0.04 * 91 / 360) ** (1 / 91) - 1) * 100          # 4% quarterly, undone
    flat = curve.fed_path(s, overnight, today)
    assert flat.step_bp.abs().max() < 1.5                                    # compounding only, no real steps
    up = curve.fed_path(strip([4.0, 4.25, 4.5, 4.75] + [4.75] * 8), 4.0, today)
    assert up.rate.iloc[-1] > 4.5 and up.attrs["max_error_bp"] < 3
    bump = [4 + 0.02 * k for k in range(14)]; bump[6] += 0.05
    rc = curve.rich_cheap(strip(bump))
    assert rc.residual_bp.idxmax() == 6 and rc.residual_bp[6] == pytest.approx(5)


def test_convexity_sign():
    raw = pd.DataFrame([dict(contract="x", year=2030, month=12, price=96, volume=1e5, asof=pd.Timestamp("2026-12-14"))])
    s = curve.build_strip(raw, dt.date(2026, 12, 15), 100)
    assert 7 < s.convexity_bp[0] < 10 and s.forward[0] < s.futures_rate[0]


def test_statistics():
    r = np.random.default_rng(0)
    x = r.normal(0.1, 1, 2520)
    lo, hi = stats.bootstrap_sharpe(x, n=500)
    assert lo < stats.sharpe(x) < hi
    assert stats.psr(x, stats.sharpe(x)) == pytest.approx(0.5)
    noise = [stats.pbo(np.random.default_rng(s).normal(0, 1, (1600, 20)), 8) for s in range(20)]
    assert 0.35 < np.mean(noise) < 0.65
    skill = r.normal(0, 1, (1600, 20)); skill[:, 4] += 0.3
    assert stats.pbo(skill, 8) < 0.05
    assert stats.max_drawdown([1, -3, 1]) == 3


def test_execution_simulator():
    a = execution.simulate((2, 5, 10), (0.5, 0.5), 10_000, 1, n_sims=60, workers=1)
    b = execution.simulate((2, 5, 10), (0.5, 0.5), 10_000, 1, n_sims=60, workers=7)
    np.testing.assert_array_equal(a["cost"], b["cost"])
    m = execution.market_stats(2000)
    assert m["tracking_rms"] < 1.5 and 1 <= m["spread"] < 1.5 and 0.1 < m["mid_vol"] < 0.25
    # a tiny order in a still market pays half a tick on every leg
    t = execution.simulate((2, 5, 10), (0.5, 0.5), 800, 0, n_sims=400)
    w = np.array(t["lots"]); c = [engine.CONTRACTS[k] for k in (2, 5, 10)]
    half = sum(0.5 * q * k["tick"] for q, k in zip(w, c)) / (w[1] * c[1]["dv01"])
    assert t["cost"].mean() == pytest.approx(half, rel=0.1)


def test_overnight_rate_ignores_fixings_before_the_last_decision():
    ix = pd.DatetimeIndex(["2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11"])
    assert curve.overnight_rate(pd.Series([3.9, 3.9, 4.15, 4.13], ix), dt.date(2026, 12, 14)) == pytest.approx(4.14)
