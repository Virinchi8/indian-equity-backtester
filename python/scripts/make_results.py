#!/usr/bin/env python3
"""Run every experiment and write web/data/results.json + docs/*.png.

    python scripts/make_results.py                 # synthetic lab worlds (always available)
    python scripts/make_results.py --real data/real/prices.csv   # additionally run on real NSE data

Every number the dashboard and README quote comes from this file.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from backtester import engine, metrics as M, strategies as S, walkforward as W  # noqa: E402
from backtester.costs import CostModel  # noqa: E402
from backtester.market import load_prices_csv  # noqa: E402
from backtester.synthetic import make_market  # noqa: E402

WARM = 300
STEP = 5                      # keep every 5th day in the JSON
CANON = {
    "Equal-weight members (benchmark)": S.equal_weight(),
    "Momentum 12-1, top 15": S.momentum(252, 21, 15),
    "Low volatility, top 15": S.low_vol(63, 15),
    "Short-term reversal, top 15": S.reversal(21, 15),
}
FAMILIES = ["momentum", "low_vol", "reversal"]
R = lambda x, n=4: None if x is None or not np.isfinite(x) else round(float(x), n)  # noqa: E731


def curve(eq, step=STEP):
    e = np.asarray(eq, float); e = e / e[0]
    idx = np.arange(0, len(e), step)
    if idx[-1] != len(e) - 1:
        idx = np.append(idx, len(e) - 1)
    return idx, [R(e[i], 4) for i in idx]


def stats_block(res, bench_ret, rf, start=WARM):
    eq = res.equity[start:]
    r = eq[1:] / eq[:-1] - 1
    tr = res.traded[start:]
    cost = float(sum(v[start:].sum() for v in res.fees.values()) + res.slippage[start:].sum())
    s = M.summary(eq, tr, cost, rf, bench_ret[start:start + len(r)])
    lo, hi, _ = M.block_bootstrap_sharpe(r, rf, seed=1)
    s["sharpe_lo"], s["sharpe_hi"] = lo, hi
    s["psr0"] = M.prob_sharpe_gt(r, 0.0, rf)
    return {k: R(v, 4) for k, v in s.items()}


def world(seed, sig, label, rf, market=None, grid_families=FAMILIES, full_wf=True):
    m = market or make_market(seed, signal_strength=sig)
    runs = {n: engine.run(m, f, cash_rate=rf) for n, f in CANON.items()}
    bench = runs["Equal-weight members (benchmark)"].returns
    dates_idx, _ = curve(runs["Equal-weight members (benchmark)"].equity[WARM:])
    out = {"label": label, "synthetic": bool(m.meta.get("synthetic")), "seed": seed, "signal": sig,
           "n_days": int(m.T), "n_symbols": int(m.N),
           "dates": [str(m.dates[WARM + i]) for i in dates_idx], "strategies": [], "walk_forward": []}
    for n, res in runs.items():
        _, c = curve(res.equity[WARM:])
        st = stats_block(res, bench, rf)
        if res is runs["Equal-weight members (benchmark)"]:
            for k in ("alpha", "beta", "alpha_t"):
                st.pop(k, None)
        out["strategies"].append({"name": n, "equity": c, "stats": st})
    if full_wf:
        for fam in grid_families:
            grid = S.GRIDS[fam]
            wf = W.walk_forward(m, fam, S.FACTORIES[fam], grid, rf=rf, cash_rate=rf, warmup=WARM, bench_returns=bench)
            a = wf.folds[0].test[0]
            oos = wf.oos_equity
            r = oos[1:] / oos[:-1] - 1
            ew_eq = runs["Equal-weight members (benchmark)"].equity[a:]
            ew_r = ew_eq[1:] / ew_eq[:-1] - 1
            dsr, sr0 = M.deflated_sharpe(wf.ir_best_returns, wf.grid_ir, 0.0)
            act = M.appraisal_returns(r, ew_r[: len(r)])
            ir_oos = M.sharpe(act, 0.0)
            ilo, ihi, _ = M.block_bootstrap_sharpe(act, 0.0, seed=3)
            lo, hi, _ = M.block_bootstrap_sharpe(r, rf, seed=2)
            ia, _, ta = (lambda t: (t[0], t[1], t[2]))(M.alpha_beta(r, ew_r[: len(r)], rf))
            _, c_oos = curve(oos)
            _, c_ew = curve(ew_eq[: len(oos)])
            out["walk_forward"].append({
                "family": fam, "n_configs": len(grid),
                "oos_dates": [str(wf.oos_dates[i]) for i in curve(oos)[0]],
                "oos_equity": c_oos, "ew_equity": c_ew,
                "oos_sharpe": R(M.sharpe(r, rf)), "oos_sharpe_lo": R(lo), "oos_sharpe_hi": R(hi),
                "ew_sharpe_same_period": R(M.sharpe(ew_r, rf)),
                "oos_alpha": R(ia), "oos_alpha_t": R(ta), "oos_max_dd": R(M.max_drawdown(oos)),
                "oos_cagr": R(M.cagr(oos)),
                "hindsight_best": wf.hindsight_best, "hindsight_sharpe": R(wf.hindsight_sharpe),
                "ir_best": wf.ir_best, "ir_hindsight": R(wf.ir_best_value), "ir_oos": R(ir_oos), "ir_oos_lo": R(ilo), "ir_oos_hi": R(ihi),
                "ir_dsr": R(dsr), "ir_sr0": R(sr0),
                "trial_sharpes": [R(x, 3) for x in wf.grid_sharpes],
                "folds": [{"test_start": str(m.dates[f.test[0]]), "test_end": str(m.dates[f.test[1] - 1]),
                           "chosen": {k: v for k, v in f.chosen.items()}, "is_sharpe": R(f.is_sharpe, 2),
                           "oos_sharpe": R(f.oos_sharpe, 2), "oos_return": R(f.oos_return, 4)} for f in wf.folds],
                "costs_paid": R(wf.oos_costs, 0),
            })
    return out, m


def one_seed(args):
    seed, sig, rf = args
    m = make_market(seed, signal_strength=sig)
    ew = engine.run(m, S.equal_weight(), cash_rate=rf)
    row = {"seed": seed, "signal": sig}
    for fam in FAMILIES:
        wf = W.walk_forward(m, fam, S.FACTORIES[fam], S.GRIDS[fam], rf=rf, cash_rate=rf, warmup=WARM,
                            bench_returns=ew.returns)
        r = wf.oos_equity[1:] / wf.oos_equity[:-1] - 1
        a = wf.folds[0].test[0]
        er = ew.equity[a:a + len(wf.oos_equity)]
        er_r = er[1:] / er[:-1] - 1
        row[fam] = {"hindsight": float(wf.hindsight_sharpe), "oos": float(M.sharpe(r, rf)),
                    "ew": float(M.sharpe(er_r, rf)), "is": float(np.mean([f.is_sharpe for f in wf.folds])),
                    "ir_hindsight": float(wf.ir_best_value), "ir_oos": float(M.sharpe(M.appraisal_returns(r, er_r), 0.0)),
                    "dsr": float(M.deflated_sharpe(wf.ir_best_returns, wf.grid_ir, 0.0)[0])}
    return row


def cost_sensitivity(seed, sig, rf, mults=(0, 0.5, 1, 2, 3, 4)):
    m = make_market(seed, signal_strength=sig)
    out = {"mults": list(mults), "series": []}
    for n, f in CANON.items():
        sh, cg = [], []
        for k in mults:
            res = engine.run(m, f, costs=CostModel().scaled(k), cash_rate=rf)
            eq = res.equity[WARM:]
            sh.append(R(M.sharpe(eq[1:] / eq[:-1] - 1, rf), 3)); cg.append(R(M.cagr(eq), 4))
        out["series"].append({"name": n, "sharpe": sh, "cagr": cg})
    return out


def survivorship(rf, seeds=range(8)):
    rows = []
    for s in seeds:
        m = make_market(s, delist_rate=0.08, terminal_drop=0.6)
        full = engine.run(m, S.equal_weight(), cash_rate=rf)
        sv = m.survivors_only(); sv.member = sv.listed.copy()
        svr = engine.run(sv, S.equal_weight(), cash_rate=rf)
        rows.append({"seed": s, "n_delisted": int(m.meta["n_delisted"]), "pit_cagr": R(M.cagr(full.equity[WARM:])),
                     "survivor_cagr": R(M.cagr(svr.equity[WARM:])),
                     "pit_final": R(full.equity[-1] / full.equity[WARM], 3),
                     "survivor_final": R(svr.equity[-1] / svr.equity[WARM], 3)})
    m = make_market(0, delist_rate=0.08, terminal_drop=0.6)
    full = engine.run(m, S.equal_weight(), cash_rate=rf)
    sv = m.survivors_only(); sv.member = sv.listed.copy()
    svr = engine.run(sv, S.equal_weight(), cash_rate=rf)
    idx, a = curve(full.equity[WARM:]); _, b = curve(svr.equity[WARM:])
    return {"rows": rows, "dates": [str(m.dates[WARM + i]) for i in idx], "pit": a, "survivors": b,
            "mean_gap_cagr": R(np.mean([r["survivor_cagr"] - r["pit_cagr"] for r in rows]))}


def leak_demo(rf):
    m = make_market(2, n_days=1500, n_stocks=60, index_size=40, signal_strength=0.4)

    def cheat(v):
        t = v.t
        nxt = np.log(m.close[min(t + 21, m.T - 1)] / m.close[t])
        ok = v.investable & np.isfinite(nxt)
        w = np.zeros(m.N); idx = np.flatnonzero(ok)[np.argsort(-nxt[ok])][:10]; w[idx] = 0.1
        return w
    h = engine.run(m, S.momentum(252, 21, 10), cash_rate=rf).returns[WARM:]
    c = engine.run(m, cheat, cash_rate=rf).returns[WARM:]
    return {"honest_sharpe": R(M.sharpe(h, rf), 2), "leaky_sharpe": R(M.sharpe(c, rf), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real"); ap.add_argument("--seeds", type=int, default=16)
    ap.add_argument("--rf", type=float, default=0.06)
    a = ap.parse_args()
    rf = a.rf
    t0 = time.time()
    res = {"meta": {"rf": rf, "warmup_days": WARM, "step": STEP, "capital": 1e7,
                    "costs": CostModel().__dict__, "round_trip_statutory": R(CostModel().round_trip_fraction(), 6)}}
    worlds = []
    for key, sig, label in (("planted", 0.4, "Planted-signal world"), ("null", 0.0, "Null world (no edge exists)")):
        w, _ = world(0, sig, label, rf)
        w["key"] = key
        worlds.append(w)
        print(key, "done", round(time.time() - t0), "s", flush=True)
    if a.real:
        m = load_prices_csv(a.real)
        w, _ = world(0, 0.0, "Real NSE data", rf, market=m)
        w["key"] = "real"; worlds.append(w)
    res["worlds"] = worlds
    jobs = [(s, sig, rf) for sig in (0.4, 0.0) for s in range(a.seeds)]
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(one_seed, jobs))
    res["study"] = {"seeds": a.seeds, "rows": rows}
    print("study done", round(time.time() - t0), "s", flush=True)
    res["costs"] = cost_sensitivity(0, 0.4, rf)
    res["survivorship"] = survivorship(rf)
    res["leak"] = leak_demo(rf)
    out = ROOT / "web" / "data"; out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(res, separators=(",", ":")))
    print("wrote", out / "results.json", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
