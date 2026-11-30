import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { sharpe, sortino, maxDrawdown, drawdown, cagr, calmar, returns, mean, std } from '../src/metrics.js';

const close = (a, b, tol = 1e-9) => assert.ok(Math.abs(a - b) <= tol * Math.max(1, Math.abs(b)), `${a} vs ${b}`);

test('sharpe hand value, scale invariance, risk-free handling', () => {
  const r = [0.01, -0.01, 0.02, 0, 0.005];
  close(sharpe(r), (mean(r) / std(r)) * Math.sqrt(252));
  close(sharpe(r.map((x) => 2 * x)), sharpe(r));
  assert.ok(sharpe(r, 0.06) < sharpe(r));
  assert.ok(Number.isNaN(sharpe(new Array(10).fill(0.001))));
});

test('sortino ignores upside volatility', () => {
  const base = Array.from({ length: 100 }, (_, i) => (i % 2 ? -0.01 : 0.01));
  const up = base.map((x, i) => (i % 2 ? x : 0.05));
  assert.ok(sortino(up) > sortino(base));
});

test('drawdown is measured from the running peak', () => {
  const eq = [100, 120, 90, 110, 80, 130];
  close(maxDrawdown(eq), 80 / 120 - 1);
  assert.equal(drawdown(eq).at(-1), 0);
  assert.equal(maxDrawdown([1, 2, 3]), 0);
});

test('cagr and calmar', () => {
  const eq = [1]; for (let i = 0; i < 252; i++) eq.push(eq.at(-1) * 1.0005);
  close(cagr(eq), 1.0005 ** 252 - 1);
  assert.ok(Number.isNaN(calmar(eq)));
});

test('JavaScript reproduces every Python metric on three 2,200-day equity curves', () => {
  const cases = JSON.parse(readFileSync(new URL('../data/crosscheck.json', import.meta.url)));
  assert.equal(cases.length, 3);
  for (const c of cases) {
    assert.ok(c.equity.length > 2000);
    const r = returns(c.equity);
    close(sharpe(r, c.rf), c.sharpe);
    close(sortino(r, c.rf), c.sortino);
    close(maxDrawdown(c.equity), c.max_dd);
    close(cagr(c.equity), c.cagr);
    close(calmar(c.equity), c.calmar);
    const dd = drawdown(c.equity).slice(-5);
    dd.forEach((x, i) => close(x, c.drawdown_tail[i]));
  }
});
