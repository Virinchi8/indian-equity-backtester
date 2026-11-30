"""Hand-rolled mutation testing: break the code in a plausible way, require the suite to notice.

    python scripts/mutation_check.py          # exits non-zero if any mutant survives

Each mutant is a one-line change to a bug that would silently flatter a backtest.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "backtester"

MUTANTS = [
    ("engine.py", "px = open_[t]", "px = close[t]", "fills at the same day's close instead of next open"),
    ("engine.py", "self.close = m.close[: t + 1]", "self.close = m.close[: t + 2]", "strategy sees tomorrow's close"),
    ("engine.py", "self.open = m.open[: t + 1]", "self.open = m.open[: t + 2]", "strategy sees tomorrow's open"),
    ("engine.py", "w = np.where(v.investable & np.isfinite(w) & (w > 0), w, 0.0)", "w = np.where(np.isfinite(w) & (w > 0), w, 0.0)", "non-members may be held"),
    ("engine.py", "scale = 1.0 if need <= max(cash, 0.0) else max(cash, 0.0) / need", "scale = 1.0", "buys can overdraw cash"),
    ("engine.py", "proceeds = float(np.sum(sell_val * (1 - sl_s)))", "proceeds = float(np.sum(sell_val))", "no slippage on sells"),
    ("engine.py", "hist = close[lo:t]", "hist = close[lo:t + 1]", "cost model peeks at today's close"),
    ("engine.py", "st.cash += proceeds.sum() - sum(f.values())", "st.cash += proceeds.sum()", "delisting sale is free"),
    ("engine.py", "traded[i] += float(buy_val.sum() + sell_val.sum())", "traded[i] += float(buy_val.sum())", "turnover ignores sells"),
    ("engine.py", "if t in rb and t < end - 1:", "if t in rb:", "decision on last day (stitching double-trades)"),
    ("costs.py", '"stamp": self.stamp_buy * b,', '"stamp": self.stamp_buy * (b + s),', "stamp duty on sells too"),
    ("costs.py", '"stt": self.stt * turnover,', '"stt": self.stt * b,', "STT only on buys"),
    ("costs.py", "gst = self.gst * (brokerage + exch + sebi)", "gst = self.gst * (brokerage + exch + sebi + self.stt * turnover)", "GST charged on STT"),
    ("costs.py", "return self.slippage_scale * (self.half_spread + self.impact_k * sigma * np.sqrt(part))", "return self.slippage_scale * (self.half_spread + self.impact_k * sigma * part)", "linear instead of sqrt impact"),
    ("costs.py", "dp_per_sell_scrip * n_sell_scrips", "dp_per_sell_scrip * (1 if n_sell_scrips else 0)", "DP per day instead of per scrip"),
    ("membership.py", "any(s <= d < e for s, e in", "any(s < d <= e for s, e in", "membership changes a day late"),
    ("membership.py", "status = \"inherited\"", "status = \"inherited\"; last = last", "noop (control)"),
    ("strategies.py", "score = v.close[t - skip] / v.close[t - lookback] - 1.0", "score = v.close[t] / v.close[t - lookback] - 1.0", "momentum without the skip month"),
    ("strategies.py", "return _top_k(sd, v.investable, k, largest=False)", "return _top_k(sd, v.investable, k, largest=True)", "low-vol buys the HIGH vol names"),
    ("walkforward.py", "tr = (a - train, a)", "tr = (a - train + test, a + test)", "selection window overlaps the test window"),
    ("walkforward.py", "seg_start = a if j == 0 else a - 1", "seg_start = a", "portfolio not carried across folds"),
    ("metrics.py", "* math.sqrt(ANN)) if sd > 1e-12", "* math.sqrt(ANN - 2)) if sd > 1e-12", "wrong annualisation"),
    ("metrics.py", "return e / np.maximum.accumulate(e) - 1.0", "return e / e[0] - 1.0", "drawdown from the start, not the peak"),
    ("metrics.py", "(1 - gam) * ND.inv_cdf(1 - 1 / N) + gam * ND.inv_cdf(1 - 1 / (N * math.e))", "(1 - gam) * ND.inv_cdf(1 - 1 / N)", "deflated Sharpe drops a term"),
    ("synthetic.py", "gap = overnight_share * r + gap_noise", "gap = 0.0 * r + gap_noise", "no overnight gap in the world"),
]


def main() -> int:
    survivors = []
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    for fname, old, new, why in MUTANTS:
        if why.startswith("noop"):
            continue
        path = B / fname
        src = path.read_text()
        if old not in src:
            print(f"?? pattern not found in {fname}: {old[:50]}")
            survivors.append(why + " (pattern missing)")
            continue
        shutil.rmtree(B / "__pycache__", ignore_errors=True)
        path.write_text(src.replace(old, new, 1))
        try:
            r = subprocess.run([sys.executable, "-W", "ignore", "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider",
                                str(ROOT / "tests")], capture_output=True, text=True, env=env, cwd=ROOT)
        finally:
            path.write_text(src)
        caught = r.returncode != 0
        print(("caught   " if caught else "SURVIVED ") + f"{fname:16s} {why}")
        if not caught:
            survivors.append(why)
    shutil.rmtree(B / "__pycache__", ignore_errors=True)
    print(f"\n{len(MUTANTS) - 1 - len(survivors)}/{len(MUTANTS) - 1} mutants caught")
    return 1 if survivors else 0


if __name__ == "__main__":
    sys.exit(main())
