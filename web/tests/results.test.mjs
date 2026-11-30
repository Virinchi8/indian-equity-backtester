import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { drawdown, maxDrawdown } from '../src/metrics.js';

const R = JSON.parse(readFileSync(new URL('../data/results.json', import.meta.url)));

test('every world has a benchmark and three strategies with aligned curves', () => {
  assert.ok(R.worlds.length >= 2);
  for (const w of R.worlds) {
    assert.equal(w.strategies.length, 4);
    assert.ok(w.strategies.some((s) => s.name.startsWith('Equal-weight')));
    for (const s of w.strategies) {
      assert.equal(s.equity.length, w.dates.length);
      assert.equal(s.equity[0], 1);
      assert.ok(s.equity.every((x) => x > 0 && Number.isFinite(x)));
    }
    assert.deepEqual([...w.dates].sort(), w.dates);
  }
});

test('reported statistics are internally consistent', () => {
  for (const w of R.worlds) for (const s of w.strategies) {
    const x = s.stats;
    assert.ok(x.sharpe_lo < x.sharpe && x.sharpe < x.sharpe_hi, `${s.name}: CI must bracket the estimate`);
    assert.ok(x.max_dd <= 0 && x.max_dd > -1);
    assert.ok(x.psr0 >= 0 && x.psr0 <= 1);
    assert.ok(x.cost_drag_pa >= 0 && x.turnover_pa >= 0);
    // downsampled curve can only understate the daily max drawdown, never overstate it
    assert.ok(maxDrawdown(s.equity) >= x.max_dd - 1e-3, `${s.name}: plotted drawdown deeper than daily one`);
    assert.ok(Math.abs(drawdown(s.equity).at(-1)) <= 1);
  }
});

test('walk-forward blocks: folds are contiguous years and probabilities are probabilities', () => {
  for (const w of R.worlds) for (const f of w.walk_forward) {
    assert.ok(f.ir_dsr >= 0 && f.ir_dsr <= 1);
    assert.equal(f.trial_sharpes.length, f.n_configs);
    assert.ok(f.oos_sharpe_lo < f.oos_sharpe && f.oos_sharpe < f.oos_sharpe_hi);
    assert.ok(f.hindsight_sharpe >= Math.max(...f.trial_sharpes) - 1e-3, 'hindsight best must be the max over trials');
    assert.ok(f.folds.length >= 4);
    for (let i = 1; i < f.folds.length; i++) assert.ok(f.folds[i].test_start > f.folds[i - 1].test_end);
    assert.equal(f.oos_equity.length, f.oos_dates.length);
  }
});

test('the story the dashboard tells is what the numbers say', () => {
  const planted = R.worlds.find((w) => w.key === 'planted'), nul = R.worlds.find((w) => w.key === 'null');
  const mom = (w) => w.walk_forward.find((f) => f.family === 'momentum');
  assert.ok(mom(planted).ir_dsr > 0.95, 'planted momentum edge should be detected');
  assert.ok(mom(planted).oos_alpha > 0.03);
  const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length;
  const rows = R.study.rows.filter((r) => r.signal === 0);
  for (const fam of ['momentum', 'low_vol', 'reversal']) {
    assert.ok(mean(rows.map((r) => r[fam].is)) > mean(rows.map((r) => r[fam].oos)), `${fam}: in-sample must beat out-of-sample in a null world`);
  }
  assert.ok(R.survivorship.mean_gap_cagr > 0.01);
  assert.ok(R.leak.leaky_sharpe > 2 * R.leak.honest_sharpe);
  assert.ok(nul.synthetic && planted.synthetic);
});

test('cost sensitivity: more cost never raises the Sharpe of a trading strategy', () => {
  for (const s of R.costs.series.filter((x) => !x.name.startsWith('Equal'))) {
    for (let i = 1; i < s.sharpe.length; i++) assert.ok(s.sharpe[i] <= s.sharpe[i - 1] + 1e-9, s.name);
  }
});
