#!/usr/bin/env python3
"""Render docs/*.png from web/data/results.json (same numbers as the dashboard)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
R = json.loads((ROOT / "web/data/results.json").read_text())
OUT = ROOT / "docs"; OUT.mkdir(exist_ok=True)
C = ["#257de0", "#f47230", "#00b894", "#191919"]
LS = ["-", "--", "-.", ":"]
FAM = {"momentum": "Momentum 12-1", "low_vol": "Low volatility", "reversal": "Short-term reversal"}


def yf(d):
    y, m, dd = map(int, d.split("-")); return y + (m - 1) / 12 + dd / 365


def style(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(color="#ececea", lw=0.8); ax.set_axisbelow(True)


# 1. equity curves, both worlds
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
for ax, w in zip(axs, R["worlds"][:2]):
    x = [yf(d) for d in w["dates"]]
    for i, k in enumerate([1, 2, 3, 0]):
        s = w["strategies"][k]; ax.plot(x, s["equity"], C[i], ls=LS[i], lw=1.8, label=s["name"])
    ax.set_yscale("log"); ax.set_title(w["label"], fontsize=11); ax.set_xlabel("year (synthetic calendar)"); style(ax)
    ax.set_yticks([0.5, 1, 2, 5, 10]); ax.set_yticklabels(["0.5", "1", "2", "5", "10"])
axs[0].set_ylabel("growth of 1, after costs"); axs[0].legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(OUT / "equity_curves.png", dpi=150); plt.close(fig)

# 2. walk-forward momentum, both worlds
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, w in zip(axs, R["worlds"][:2]):
    f = next(x for x in w["walk_forward"] if x["family"] == "momentum"); x = [yf(d) for d in f["oos_dates"]]
    ax.plot(x, f["oos_equity"], C[0], lw=2, label=f"walk-forward momentum (OOS Sharpe {f['oos_sharpe']:.2f})")
    ax.plot(x, f["ew_equity"], C[3], ls=":", lw=1.8, label=f"equal-weight (Sharpe {f['ew_sharpe_same_period']:.2f})")
    ax.set_title(f"{w['label']}: out of sample only", fontsize=11); ax.set_xlabel("year (synthetic calendar)"); style(ax); ax.legend(frameon=False, fontsize=8)
axs[0].set_ylabel("growth of 1, after costs"); fig.tight_layout(); fig.savefig(OUT / "walk_forward.png", dpi=150); plt.close(fig)

# 3. selection bias
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
for ax, sig, ttl in zip(axs, (0.0, 0.4), ("Null world (no edge)", "Planted-edge world")):
    rows = [r for r in R["study"]["rows"] if r["signal"] == sig]; fams = list(FAM)
    a = [np.mean([r[f]["is"] for r in rows]) for f in fams]; b = [np.mean([r[f]["oos"] for r in rows]) for f in fams]
    xx = np.arange(3); ax.bar(xx - 0.2, a, 0.38, color=C[0], label="window it was chosen on"); ax.bar(xx + 0.2, b, 0.38, color=C[1], label="next year (out of sample)")
    ax.set_xticks(xx); ax.set_xticklabels([FAM[f] for f in fams], fontsize=9); ax.axhline(0, color="#b9b9b4", lw=1); ax.set_title(f"{ttl}, mean of {len(rows)} markets", fontsize=11); style(ax)
axs[0].set_ylabel("Sharpe ratio"); axs[0].legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(OUT / "selection_bias.png", dpi=150); plt.close(fig)

# 4. costs + survivorship
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
c = R["costs"]
for i, k in enumerate([1, 2, 3, 0]): axs[0].plot(c["mults"], c["series"][k]["sharpe"], C[i], ls=LS[i], marker="o", ms=4, lw=1.8, label=c["series"][k]["name"])
axs[0].axhline(0, color="#b9b9b4", lw=1); axs[0].set_xlabel("cost multiplier (1 = modelled)"); axs[0].set_ylabel("net Sharpe"); axs[0].legend(frameon=False, fontsize=8); style(axs[0])
s = R["survivorship"]; x = [yf(d) for d in s["dates"]]
axs[1].plot(x, s["pit"], C[0], lw=2, label="point-in-time members"); axs[1].plot(x, s["survivors"], C[1], ls="--", lw=2, label="survivors only (biased)")
axs[1].set_yscale("log"); axs[1].set_xlabel("year (synthetic calendar)"); axs[1].set_ylabel("growth of 1"); axs[1].legend(frameon=False, fontsize=8); style(axs[1])
axs[1].set_yticks([1, 2, 3]); axs[1].set_yticklabels(["1", "2", "3"])
fig.tight_layout(); fig.savefig(OUT / "costs_survivorship.png", dpi=150); plt.close(fig)
print("figures written")
