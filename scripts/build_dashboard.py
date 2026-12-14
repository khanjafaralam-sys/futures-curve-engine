"""Put the results into one self-contained HTML page and draw the LinkedIn image."""
import json
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "results" / "results.json").read_text())
eq = pd.read_csv(ROOT / "results" / "equity.csv", index_col=0, parse_dates=True)
wk = eq.iloc[sorted({*range(0, len(eq), 5), len(eq) - 1})]
R["equity"] = {"d": [str(d.date()) for d in wk.index], **{c: wk[c].round(0).tolist() for c in wk}}
html = (ROOT / "dashboard" / "template.html").read_text(encoding="utf-8")
html = html.replace("/*DATA*/", json.dumps(R).replace("</", "<\\/"))
(ROOT / "dashboard" / "index.html").write_text(html, encoding="utf-8")

P = R["methods"]["pca"]
plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
fig, ax = plt.subplots(figsize=(12, 12), dpi=100)
fig.subplots_adjust(left=0.09, right=0.84, top=0.76, bottom=0.12)
for col, c, lab in (("pca_gross", "#257de0", "Before costs"), ("pca_net", "#f47230", "After costs")):
    ax.plot(wk.index, wk[col] / 1e6, color=c, lw=2.5, solid_joinstyle="round")
    ax.annotate(f"{lab}\n{'−' if eq[col].iloc[-1] < 0 else '+'}${abs(eq[col].iloc[-1]) / 1e6:.2f}m", (eq.index[-1], eq[col].iloc[-1] / 1e6),
                xytext=(10, 0), textcoords="offset points", va="center", fontsize=18, color="#191919")
ax.axhline(0, color="#666666", lw=1)
ax.grid(axis="y", color="#e6e6e3", lw=1); ax.set_axisbelow(True)
ax.spines[:].set_visible(False); ax.tick_params(length=0, labelsize=16, colors="#666666"); ax.tick_params(axis="x", pad=12)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.1f}".replace("-", "−"))
ax.margins(x=0.01)
fig.text(0.05, 0.925, "My curve strategy made money.\nThen I charged it for trading.", fontsize=34, weight="bold", color="#191919", va="center", linespacing=1.25)
fig.text(0.05, 0.825, f"PCA-neutral US Treasury butterflies, walk-forward {R['oos'][0][:4]}–{R['oos'][1][:4]}. Cumulative P&L, $ million.\n"
         f"Sharpe {P['gross']['sharpe']:.2f} before costs, −{abs(P['net']['sharpe']):.2f} after.", fontsize=18, color="#666666", va="center", linespacing=1.5)
fig.text(0.05, 0.045, "Simulated on Treasury par yields, with assumed futures costs and $10k daily volatility per open trade.\nData: US Treasury, New York Fed.", fontsize=14, color="#666666", va="center")
fig.savefig(ROOT / "docs" / "linkedin.png", facecolor="white")
print("dashboard/index.html and docs/linkedin.png written")
