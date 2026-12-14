"""Download and cache public data.

Sources
  Treasury par yields   home.treasury.gov (official, daily, ~3:30pm New York)
  SOFR / EFFR fixings   markets.newyorkfed.org (official)
  SOFR futures strip    Yahoo chart endpoint (unofficial, snapshot only)
  Treasury futures      Yahoo chart endpoint (continuous front month, NOT roll adjusted)
"""
from __future__ import annotations

import datetime as dt
import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DATA = ROOT / "data"

TENORS = [2, 3, 5, 7, 10, 20, 30]
MONTH = {"H": 3, "M": 6, "U": 9, "Z": 12}
UA = {"User-Agent": "Mozilla/5.0"}


def _get(url: str, params: dict | None = None, tries: int = 4) -> requests.Response:
    err: Exception | None = None
    for k in range(tries):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=60)
            if r.status_code in (200, 404):
                return r
            err = RuntimeError(f"HTTP {r.status_code} from {url}")
        except requests.RequestException as e:
            err = e
        time.sleep(2 * (k + 1))
    raise RuntimeError(f"download failed: {url}") from err


def fetch_treasury(start: int = 2000, end: int | None = None) -> pd.DataFrame:
    end = end or dt.date.today().year
    frames = []
    for y in range(start, end + 1):
        f = RAW / f"treasury_{y}.csv"
        if not f.exists() or y >= dt.date.today().year:
            r = _get(
                "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
                f"daily-treasury-rates.csv/{y}/all?type=daily_treasury_yield_curve"
                f"&field_tdr_date_value={y}&page&_format=csv"
            )
            if not r.text.startswith("Date"):
                raise RuntimeError(f"unexpected Treasury response for {y}")
            f.write_text(r.text, encoding="utf-8")
        frames.append(pd.read_csv(f))
    d = pd.concat(frames)
    d["Date"] = pd.to_datetime(d["Date"], format="%m/%d/%Y")
    d = d.set_index("Date").sort_index()
    d = d[~d.index.duplicated()]
    ren = {"3 Mo": 0.25, "6 Mo": 0.5, "1 Yr": 1.0} | {f"{t} Yr": float(t) for t in TENORS}
    d = d[list(ren)].rename(columns=ren).apply(pd.to_numeric, errors="coerce")
    d.columns.name = "tenor"
    return d


def fetch_fixing(kind: str) -> pd.Series:
    path = {"SOFR": "secured/sofr", "EFFR": "unsecured/effr"}[kind]
    start = {"SOFR": "2018-04-02", "EFFR": "2000-07-03"}[kind]
    r = _get(
        f"https://markets.newyorkfed.org/api/rates/{path}/search.json",
        dict(startDate=start, endDate=dt.date.today().isoformat()),
    )
    rows = r.json()["refRates"]
    s = pd.Series({pd.Timestamp(x["effectiveDate"]): float(x["percentRate"])
                   for x in rows if "percentRate" in x}, name=kind)
    return s.sort_index()


def _yahoo(sym: str, start: str) -> tuple[pd.DataFrame, dict]:
    p1 = int(pd.Timestamp(start).timestamp())
    r = _get(f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}",
             dict(period1=p1, period2=int(time.time()) + 86400, interval="1d"))
    res = r.json()["chart"]["result"]
    if not res or not res[0].get("timestamp"):
        return pd.DataFrame(), {}
    q = res[0]["indicators"]["quote"][0]
    ix = pd.to_datetime(res[0]["timestamp"], unit="s")
    return pd.DataFrame({"close": q["close"], "volume": q["volume"]}, index=ix), res[0]["meta"]


def fetch_sofr_strip() -> pd.DataFrame:
    """Latest price for every listed three-month SOFR contract we can see."""
    y0 = dt.date.today().year
    rows = []
    for y in range(y0, y0 + 9):
        for code, m in MONTH.items():
            d, _ = _yahoo(f"SR3{code}{y % 100:02d}.CME", "2026-01-01" if y0 == 2026 else f"{y0}-01-01")
            if d.empty or d.close.dropna().empty:
                continue
            last = d.dropna(subset=["close"]).iloc[-1]
            rows.append(dict(contract=f"SR3{code}{y % 100:02d}", year=y, month=m,
                             price=round(float(last.close) * 400) / 400,
                             volume=float(last.volume or 0), asof=last.name))
            time.sleep(0.15)
    return pd.DataFrame(rows)


def fetch_treasury_futures() -> pd.DataFrame:
    out = {}
    for name, sym in {"ZT": "ZT=F", "ZF": "ZF=F", "ZN": "ZN=F", "ZB": "ZB=F"}.items():
        d, _ = _yahoo(sym, "2000-01-01")
        s = d.close
        s.index = s.index.normalize()
        out[name] = s[~s.index.duplicated(keep="last")]
        time.sleep(0.3)
    return pd.DataFrame(out).sort_index()


def refresh() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    tsy = fetch_treasury()
    tsy.to_parquet(RAW / "treasury.parquet")
    pd.DataFrame({k: fetch_fixing(k) for k in ("SOFR", "EFFR")}).to_parquet(RAW / "fixings.parquet")
    strip = fetch_sofr_strip()
    strip.to_parquet(RAW / "strip.parquet")
    # Append the snapshot so a genuine SOFR history accumulates from today on.
    hist = DATA / "strip_history.csv"
    snap = strip.assign(snapshot=dt.date.today().isoformat())
    if hist.exists():
        old = pd.read_csv(hist, parse_dates=["asof"])
        snap = pd.concat([old[old.snapshot != dt.date.today().isoformat()], snap])
    snap.to_csv(hist, index=False)
    fetch_treasury_futures().to_parquet(RAW / "tsy_futures.parquet")
    meta = dict(downloaded=dt.datetime.now().isoformat(timespec="seconds"),
                treasury_rows=len(tsy), treasury_last=str(tsy.index[-1].date()),
                strip_contracts=len(strip))
    (RAW / "meta.json").write_text(json.dumps(meta, indent=1))
    print(meta)


def load_treasury() -> pd.DataFrame:
    """Par yields (percent) on the seven traded tenors from the 30y reissue onwards."""
    d = pd.read_parquet(RAW / "treasury.parquet")
    d.columns = [float(c) for c in d.columns]
    return d


def load_funding(index: pd.DatetimeIndex) -> pd.Series:
    """Overnight financing: SOFR once it exists, EFFR before. Percent, ACT/360."""
    f = pd.read_parquet(RAW / "fixings.parquet")
    s = f["SOFR"].combine_first(f["EFFR"])
    # Fixings are published the next morning, so use the previous fixing.
    return s.reindex(s.index.union(index)).ffill().shift(1).reindex(index)


if __name__ == "__main__":
    refresh()
