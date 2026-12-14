"""Print the main numbers from results/results.json."""
import json
from pathlib import Path

R = json.loads((Path(__file__).resolve().parents[1] / "results" / "results.json").read_text())
for k in ("data", "oos", "pbo", "cost_sensitivity", "breakeven_cost", "stress", "factor_r2", "pca", "attribution", "round_trip", "futures_check"):
    print(f"\n{k}\n ", json.dumps(R[k]))
print("\ndecay")
for d in R["decay"]:
    print("  {fly:9s} {horizon:3d}d  ic {ic:+.3f}  move {move_bp:+.2f}bp  n {n}".format(**d))
for m, q in R["methods"].items():
    print("\n" + m, json.dumps({k: q[k] for k in ("net", "gross", "ci", "psr", "dsr", "hurdle", "cost_total", "gross_total", "in_market", "yearly")}))
    print("  chosen", [(y, c["lookback"], c["entry"], c["exit"]) for y, c in q["chosen"].items()])
print("\nsignals")
for s in R["signals"]:
    print(" ", {k: round(v, 2) if isinstance(v, float) else v for k, v in s.items() if k != "history"})
S = R["sofr"]
print("\nsofr", {k: v for k, v in S.items() if k != "strip"})
for x in S["strip"]:
    print("  {contract} fwd {forward:.3f} cvx {convexity_bp:.1f} res {residual_bp} fly {fly_bp}".format(**x))
E_ = R["execution"]
print("\nexecution", {k: v for k, v in E_.items() if k != "policies"})
for q in E_["policies"]:
    print(" ", {k: v for k, v in q.items() if k not in ("hist", "edges")})
