"""Full research run: backtest, validation, stress, SOFR curve and execution. Writes results/."""
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fce import backtest as bt, curve, engine, execution, pca, stats  # noqa: E402
from fce.data import RAW, TENORS  # noqa: E402

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
R: dict = {"generated": dt.datetime.now().isoformat(timespec="minutes")}

# ---------------------------------------------------------------- backtest
y, fund = bt.load_inputs()
p = bt.prepare(y, fund)
ix = y.index
runs = bt.run_grid(p)
wf = {m: bt.walk_forward(ix, runs, m) for m in bt.METHODS}
trials = np.column_stack([bt.net(runs[k])[bt.FIRST:] for k in runs])
trial_sr = np.array([stats.sharpe(trials[:, j]) for j in range(trials.shape[1])])
R["data"] = dict(first=str(ix[0].date()), last=str(ix[-1].date()), days=len(ix))
R["trials"] = [dict(method=m, **{a: getattr(bt.GRID[k], a) for a in ("lookback", "entry", "exit")},
                    sharpe=float(s)) for (m, k), s in zip(runs, trial_sr)]
R["methods"] = {}
for m, w in wf.items():
    lo, hi = stats.bootstrap_sharpe(w["net"])
    dsr, hurdle = stats.deflated_sharpe(w["net"], trial_sr)
    R["methods"][m] = dict(net=bt.summary(w["net"]), gross=bt.summary(w["gross"]), ci=[lo, hi],
                           psr=stats.psr(w["net"]), dsr=dsr, hurdle=hurdle,
                           cost_total=float(w["cost"].sum() * bt.UNIT), gross_total=float(w["gross"].sum() * bt.UNIT),
                           in_market=float((np.abs(w["legs"][:, :, 1]).sum(1) > 0).mean()),
                           chosen={str(k): vars(bt.GRID[v]) for k, v in w["chosen"].items()},
                           yearly={str(k): float(v) for k, v in
                                   pd.Series(w["net"] * bt.UNIT, w["index"]).groupby(w["index"].year).sum().items()})
R["pbo"] = stats.pbo(trials)
R["oos"] = [str(wf["pca"]["index"][0].date()), str(wf["pca"]["index"][-1].date())]
h = wf["pca"]

# Same trades, different cost level. (Configurations stay as chosen at normal cost.)
R["cost_sensitivity"] = [dict(mult=k, **{m: stats.sharpe(w["gross"] - k * w["cost"]) for m, w in wf.items()})
                         for k in (0, 0.25, 0.5, 1, 1.5, 2, 3)]
R["breakeven_cost"] = {m: float(w["gross"].sum() / w["cost"].sum()) for m, w in wf.items()}

R["stress"] = []
for label, (a, b) in bt.STRESS.items():
    row = dict(period=label, start=a, end=b)
    for m, w in wf.items():
        k = (w["index"] >= a) & (w["index"] <= b)
        row[m] = float(w["net"][k].sum() * bt.UNIT)
        row[m + "_dd"] = stats.max_drawdown(w["net"][k]) * bt.UNIT
    R["stress"].append(row)

# Is the book really factor neutral? Regress P&L on the first three principal components.
dy = y[[float(t) for t in TENORS]].diff().dropna() * 100
v, share = pca.loadings(dy.to_numpy())
fac = pd.DataFrame(dy.to_numpy() @ v, index=dy.index).reindex(h["index"])
R["factor_r2"] = {}
for m, w in wf.items():
    X = np.column_stack([np.ones(len(fac)), fac.to_numpy()])
    g = w["gross"]
    R["factor_r2"][m] = []
    for cols in ([0, 1], [0, 1, 2], [0, 1, 2, 3]):
        b = np.linalg.lstsq(X[:, cols], g, rcond=None)[0]
        R["factor_r2"][m].append(float(1 - np.var(g - X[:, cols] @ b) / np.var(g)))
R["pca"] = dict(tenors=TENORS, loadings=v.T.tolist(), share=share[:3].tolist())

# Where did the P&L come from: yield moves or carry?
R["attribution"] = {}
for part in ("move", "carry"):
    q = dict(p); q["pnl"] = {"total": p["pnl"][part]}
    tot = 0.0
    for yr, k in h["chosen"].items():
        sel = ix.year == yr
        tot += sum(bt.run_one(q, f, "pca", bt.GRID[k])["gross"][sel].sum() for f in bt.FLIES)
    R["attribution"][part] = float(tot * bt.UNIT)

# How fast the signal decays: forward fly move after the z-score, by horizon.
R["decay"] = []
f0 = (2, 5, 10)
for f in bt.FLIES:
    w = p["wings"][f]["pca"]; c = [float(t) for t in f]; Y = y[c].to_numpy()
    z = bt.run_one(p, f, "pca", engine.Config(120, 99.0, 0.0))["z"]
    for hz in (1, 5, 10, 20, 40):
        a = np.arange(bt.FIRST, len(ix) - hz - 1)
        chg = Y[a + 1 + hz] - Y[a + 1]
        ds = -(chg[:, 1] - w[a, 0] * chg[:, 0] - w[a, 1] * chg[:, 2]) * 100
        ok = np.isfinite(z[a])
        big = ok & (np.abs(z[a]) > 2)
        R["decay"].append(dict(fly=bt.name(f), horizon=hz, ic=float(np.corrcoef(z[a][ok], ds[ok])[0, 1]),
                               move_bp=float((np.sign(z[a]) * ds)[big].mean()), n=int(big.sum())))

# Cost of one round trip for a typical PCA fly, in bp of belly risk.
R["round_trip"] = []
for f in bt.FLIES:
    w = p["wings"][f]["pca"][-1]
    R["round_trip"].append(dict(fly=bt.name(f), wings=w.tolist(), cost_bp=float(
        2 * (abs(w[0]) * engine.leg_cost_bp(f[0]) + engine.leg_cost_bp(f[1]) + abs(w[1]) * engine.leg_cost_bp(f[2])))))

# Today's signals
R["signals"] = []
for f in bt.FLIES:
    w = p["wings"][f]["pca"][-1]
    Y = y[[float(t) for t in f]].to_numpy().copy()
    row = dict(fly=bt.name(f), ws=float(w[0]), wl=float(w[1]))
    for lb in (60, 120, 250):
        z, vol, hl = engine._stats(Y, w, len(Y) - 1, lb)
        row[f"z{lb}"] = float(z); row["vol_bp"] = float(vol); row[f"hl{lb}"] = float(hl) if np.isfinite(hl) else None
    s = (Y[-120:, 1] - w[0] * Y[-120:, 0] - w[1] * Y[-120:, 2]) * 100
    row["history"] = s.round(3).tolist()
    R["signals"].append(row)
R["signal_dates"] = [str(d.date()) for d in ix[-120:]]
R["yields"] = dict(tenors=TENORS, now=y.iloc[-1][[float(t) for t in TENORS]].tolist(),
                   month=y.iloc[-22][[float(t) for t in TENORS]].tolist(), year=y.iloc[-252][[float(t) for t in TENORS]].tolist())

# ---------------------------------------------------------------- check against real futures prices
fut = pd.read_parquet(RAW / "tsy_futures.parquet").reindex(ix)
size = dict(ZT=2000, ZF=1000, ZN=1000, ZB=1000)
d = ix.day.to_numpy(); mo = ix.month.to_numpy()
roll = (np.isin(mo, [2, 5, 8, 11]) & (d >= 18)) | (np.isin(mo, [3, 6, 9, 12]) & (d <= 7))
R["futures_check"] = []
for sym, ten, dv in (("ZT", 2.0, 38), ("ZF", 5.0, 42), ("ZN", 7.0, 64), ("ZB", 20.0, 115)):
    a = fut[sym].diff() * size[sym] / dv
    b = -(y[ten].diff() * 100)
    k = a.notna() & b.notna() & ~roll & (ix >= "2012-01-01")
    k &= k.shift(1, fill_value=False)
    wk = lambda s: s[k].rolling(5).sum().iloc[::5].dropna()
    R["futures_check"].append(dict(contract=sym, tenor=ten, corr=float(a[k].corr(b[k])), corr5=float(wk(a).corr(wk(b))), n=int(k.sum())))

# ---------------------------------------------------------------- SOFR curve
raw = pd.read_parquet(RAW / "strip.parquet")
today = pd.to_datetime(raw["asof"]).max().date()
fix = pd.read_parquet(RAW / "fixings.parquet")["SOFR"].dropna()
on = curve.overnight_rate(fix, today)
sigma = float(y[2.0].diff().iloc[-252:].std() * 100 * np.sqrt(252))
s = curve.build_strip(raw, today, sigma)
dfs = curve.discount_factors(s, on, today)
fed = curve.fed_path(s, on, today)
rc = curve.rich_cheap(s)
R["sofr"] = dict(asof=str(today), overnight=on, sigma_bp=sigma, dropped=len(raw) - len(s),
                 strip=json.loads(rc.assign(start=rc.start.astype(str), end=rc.end.astype(str), asof=rc["asof"].astype(str)).to_json(orient="records")),
                 swaps={str(k): curve.par_swap(dfs, today, k) for k in (1, 2, 3, 4, 5)},
                 fed=[dict(meeting=str(r.meeting), step_bp=r.step_bp, rate=r.rate) for r in fed.itertuples()],
                 fed_error_bp=fed.attrs["max_error_bp"])

# ---------------------------------------------------------------- execution
wings = p["wings"][(2, 5, 10)]["pca"][-1]
R["execution"] = dict(wings=wings.tolist(), market=execution.market_stats(), policies=[], sweep=[],
                      speed=execution.lib().fce_benchmark(10_000_000), fly="2-5-10y", dv01=10_000)
for pol, label in execution.POLICIES.items():
    r = execution.simulate((2, 5, 10), wings, 10_000, pol, n_sims=10_000)
    c = r["cost"]; hist, edges = np.histogram(c, bins=np.arange(-0.6, 1.01, 0.04))
    R["execution"]["policies"].append(dict(policy=label, lots=r["lots"], mean=float(c.mean()), sd=float(c.std()),
        p5=float(np.percentile(c, 5)), p95=float(np.percentile(c, 95)), passive=float(r["passive"].mean()), seconds=float(r["seconds"].mean()),
        unhedged=float(np.percentile(r["unhedged"], 95)), events=int(r["events"]), hist=hist.tolist(), edges=edges.round(3).tolist()))
    for vol in (0.08, 0.16, 0.32, 0.64):
        c = execution.simulate((2, 5, 10), wings, 10_000, pol, n_sims=3000, vol=vol)["cost"]
        R["execution"]["sweep"].append(dict(policy=label, vol=vol, mean=float(c.mean()), p95=float(np.percentile(c, 95))))

# Simulated cost including fees, as a share of what the backtest charges for the same trade.
fees = sum(abs(k) * engine.CONTRACTS[t]["fee"] / engine.CONTRACTS[t]["dv01"] for k, t in zip((wings[0], 1, wings[1]), (2, 5, 10)))
assumed = sum(abs(k) * engine.leg_cost_bp(t) for k, t in zip((wings[0], 1, wings[1]), (2, 5, 10)))
R["execution"].update(fees_bp=float(fees), assumed_bp=float(assumed))
for q in R["execution"]["policies"]:
    q["vs_assumed"] = (q["mean"] + fees) / assumed

eq = pd.DataFrame({f"{m}_{k}": np.cumsum(w[k]) * bt.UNIT for m, w in wf.items() for k in ("net", "gross")}, index=h["index"])
eq.to_csv(OUT / "equity.csv", float_format="%.2f")
(OUT / "results.json").write_text(json.dumps(R, indent=1, default=float))

for m, q in R["methods"].items():
    print(f"{m:7s} gross SR {q['gross']['sharpe']:6.2f}  net SR {q['net']['sharpe']:6.2f}  CI [{q['ci'][0]:.2f}, {q['ci'][1]:.2f}]  DSR {q['dsr']:.3f}  hurdle {q['hurdle']:.2f}")
print("PBO", round(R["pbo"], 3), "| best trial", round(trial_sr.max(), 2), "| median", round(float(np.median(trial_sr)), 2))
