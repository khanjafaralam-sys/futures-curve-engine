"""Python side of the C++ butterfly execution simulator."""
from __future__ import annotations

import ctypes as C
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .engine import CONTRACTS

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "build" / ("fce_sim.dll" if os.name == "nt" else "libfce_sim.so")
POLICIES = {0: "Cross all legs", 1: "Rest belly, cross wings", 2: "Rest all legs"}


class Flow(C.Structure):
    _fields_ = [(n, C.c_double) for n in
                ("limit_rate", "decay", "market_rate", "cancel_rate", "mean_size", "tilt", "vol", "corr")]


# Stylised, not fitted: there is no free order-level futures data. Volatility is the one real
# anchor (about 6bp a day and a quarter-bp tick gives roughly 0.16 ticks per root-second).
BASE = dict(limit_rate=4.0, decay=0.6, market_rate=1.5, cancel_rate=0.08, mean_size=10.0,
            tilt=1.0, vol=0.16, corr=0.9)


def build(force: bool = False) -> None:
    src = [ROOT / "cpp" / "sim.cpp", ROOT / "cpp" / "book.hpp"]
    if not force and LIB.exists() and LIB.stat().st_mtime > max(s.stat().st_mtime for s in src):
        return
    LIB.parent.mkdir(exist_ok=True)
    flags = ["-O3", "-std=c++20", "-shared"] + ([] if os.name == "nt" else ["-fPIC"])
    subprocess.run([sys.executable, "-m", "ziglang", "c++", *flags, str(src[0]), "-o", str(LIB)], check=True)


_lib = None


def lib():
    global _lib
    if _lib is None:
        build()
        _lib = C.CDLL(str(LIB))
        _lib.fce_simulate.restype = C.c_longlong
        _lib.fce_simulate.argtypes = [C.c_int, C.c_uint64, C.POINTER(Flow), C.c_int, C.c_void_p, C.c_void_p,
                                      C.c_void_p, C.c_void_p, C.c_double, C.c_void_p]
        _lib.fce_market_stats.argtypes = [C.c_uint64, C.POINTER(Flow), C.c_double, C.c_void_p]
        _lib.fce_benchmark.restype = C.c_double
        _lib.fce_benchmark.argtypes = [C.c_int]
    return _lib


def simulate(tenors, wings, dv01_usd: float, policy: int, n_sims: int = 2000, timeout: float = 120.0,
             seed: int = 1, workers: int | None = None, **flow) -> dict:
    """Buy the belly, sell the wings. Cost is in bp of belly DV01 against the arrival mid, before fees."""
    c = [CONTRACTS[t] for t in tenors]
    risk = np.array([x["dv01"] for x in c], float)
    w = np.array([wings[0], 1.0, wings[1]])
    qty = np.maximum(1, np.round(np.abs(w) * dv01_usd / risk)).astype(np.int32)
    side = np.array([-np.sign(w[0]), 1, -np.sign(w[2])], dtype=np.int32)
    tick_bp = np.array([x["tick"] for x in c]) / (qty[1] * risk[1])
    f = Flow(**{**BASE, **flow})
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    parts = [p for p in np.array_split(np.arange(n_sims), workers) if len(p)]
    L = lib()

    def job(p):
        out = np.empty((len(p), 4))
        # Seeds follow the simulation number, so results do not depend on the thread count.
        n = L.fce_simulate(len(p), seed + 1000003 * int(p[0]), C.byref(f), policy, side.ctypes.data,
                           qty.ctypes.data, tick_bp.ctypes.data, risk.ctypes.data, timeout, out.ctypes.data)
        return out, n

    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(job, parts))
    a = np.vstack([r[0] for r in res])
    return dict(cost=a[:, 0], passive=a[:, 1], seconds=a[:, 2], unhedged=a[:, 3],
                events=sum(r[1] for r in res), lots=qty.tolist())


def market_stats(seconds: float = 3000, seed: int = 3, **flow) -> dict:
    out = np.empty(4)
    f = Flow(**{**BASE, **flow})
    lib().fce_market_stats(seed, C.byref(f), seconds, out.ctypes.data)
    return dict(zip(("tracking_rms", "spread", "best_depth", "mid_vol"), out.tolist()))
