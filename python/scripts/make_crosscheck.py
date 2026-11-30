#!/usr/bin/env python3
"""Write web/data/crosscheck.json: daily equity curves + the Python metrics for them.
The JavaScript tests recompute every number from the curve and must agree to 1e-9."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
from backtester import engine, metrics as M, strategies as S  # noqa: E402
from backtester.synthetic import make_market  # noqa: E402

cases = []
for name, sig, fac in (("planted momentum", 0.4, S.momentum(252, 21, 15)), ("null reversal", 0.0, S.reversal(21, 15)),
                       ("planted equal-weight", 0.4, S.equal_weight())):
    m = make_market(0, signal_strength=sig)
    eq = [round(float(x), 6) for x in (lambda e: e / e[0])(engine.run(m, fac).equity[300:])]
    import numpy as np
    e = np.array(eq)
    r = e[1:] / e[:-1] - 1
    cases.append({"name": name, "equity": eq, "rf": 0.06,
                  "sharpe": M.sharpe(r, 0.06), "sortino": M.sortino(r, 0.06), "max_dd": M.max_drawdown(e),
                  "cagr": M.cagr(e), "calmar": M.cagr(e) / abs(M.max_drawdown(e)),
                  "drawdown_tail": [float(x) for x in M.drawdown(e)[-5:]]})
(ROOT / "web" / "data" / "crosscheck.json").write_text(json.dumps(cases, separators=(",", ":")))
print("cases:", [(c["name"], len(c["equity"]), round(c["sharpe"], 3)) for c in cases])
