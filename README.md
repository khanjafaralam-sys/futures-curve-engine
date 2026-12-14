# Futures Curve Engine

Do factor-neutral US rates butterflies still pay after realistic trading costs? **In this test, no.**
This repo builds the curve, finds the trades, simulates the execution and shows where the money goes.

![Cumulative P&L before and after costs](docs/linkedin.png)

## Result

Walk-forward, January 2012 to December 2026. Main method: PCA-neutral flies.

| | Before costs | After costs |
|---|---|---|
| Sharpe ratio | 0.11 | **-0.16** (95% range -0.52 to 0.19) |
| P&L, $10k daily volatility per open fly | +$486k | -$696k |

- **The gross profit is all carry.** Carry and rolldown earned $1,656k. Yields moved against the positions by $1,170k.
- **It would need costs 59% lower to break even.** The simulated "rest the belly, cross the wings" execution gets costs about 47% lower, which is not enough.
- **No setup stands out.** The best of 54 has a net Sharpe of about zero. Luck alone would be expected to produce 0.29. The probability of backtest overfitting is 49%.
- **The simple version did no worse.** 50/50 wings and Kalman wings end within 0.04 Sharpe of PCA.

Fifteen years of data gives a standard error of roughly 0.26 on a Sharpe ratio, so a small real edge could still hide in here.

## What is inside

| Part | File | What it does |
|---|---|---|
| SOFR curve | `fce/curve.py` | Convexity-adjusted forwards, discount factors, implied Fed path, rich/cheap |
| Factor model | `fce/pca.py` | Rolling PCA, wings neutral to level and slope |
| Kalman hedge | `fce/kalman.py` | Wing weights that drift over time |
| Bond P&L | `fce/bonds.py` | Full repricing with carry, rolldown, convexity and overnight funding |
| Backtest | `fce/engine.py`, `fce/backtest.py` | Two-day signal lag, per-leg and roll costs, yearly walk-forward |
| Statistics | `fce/stats.py` | Block bootstrap, deflated Sharpe, probability of overfitting |
| Execution | `cpp/` | C++ matching engine, three correlated books, three ways to trade a fly |

The matching engine is checked against a slow reference book on 400,000 random operations. The Python tests prove that changing future data changes no past position, that planted mean reversion is found, and that pure noise is not.

## Run it

```
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -e . pytest
refresh.bat           (download data, run research, rebuild the dashboard)
start_dashboard.bat   (open http://localhost:8765)
.venv\Scripts\python.exe -m pytest
```

No C++ compiler is needed: the `ziglang` package provides one.

## Method notes

The rules in [docs/PROTOCOL.md](docs/PROTOCOL.md) were committed before the first backtest. Two details were left open there and settled in code, also before the first run: the half-life must lie between 1 day and a quarter of the lookback, and the first selection (January 2012) has slightly under three years of history behind it.

**Changes after the first run**
1. The overnight rate in the Fed path averaged fixings from before and after the December 2026 hike. It now starts after the latest decision. The backtest is not affected.
2. The cost chart now keeps the chosen setups fixed and only scales costs. The headline numbers are not affected.

## Limits

- The backtest uses constant-maturity Treasury yields, not futures prices, because free continuous futures jump at every roll. Daily moves correlate 0.89 to 0.94 with the real contracts, matched at the nearest yield point. ZN behaves like a 7-year and ZB like a 20-year, so the 10y and 30y legs are approximations.
- Free SOFR futures history is nearly empty, so SOFR is a live snapshot and is not backtested. `refresh.bat` saves a snapshot each run to build a history.
- Contract DV01s and half-tick costs are fixed assumptions, and they may be kind: in the simulator, crossing every leg at once costs 36% more than the backtest charges.
- Order flow in the simulator is invented, not fitted. Its rankings are informative, its levels are not.
- Quarterly contracts cannot pin down each Fed meeting. The path shown is the smoothest one that fits.
- Futures prices come from Yahoo's unofficial endpoint. Check its terms before redistributing the data.

Research and education only, not trading advice.

Built with Claude Code as a coding partner.
