import { lineChart, barChart, tableHtml } from './chart.js';
import { drawdown } from './metrics.js';

const $ = (id) => document.getElementById(id);
const pct = (x, d = 1) => (Number.isFinite(x) ? `${(x * 100).toFixed(d)}%` : '–');
const num = (x, d = 2) => (Number.isFinite(x) ? x.toFixed(d) : '–');
const minus = (s) => s.replace('-', '−');
const yearFrac = (iso) => { const d = new Date(`${iso}T00:00:00Z`); const y = d.getUTCFullYear(); return y + (d - Date.UTC(y, 0, 1)) / (Date.UTC(y + 1, 0, 1) - Date.UTC(y, 0, 1)); };
const TIPX = (dates) => (x) => dates.reduce((b, d) => (Math.abs(yearFrac(d) - x) < Math.abs(yearFrac(b) - x) ? d : b), dates[0]);
const FAM = { momentum: 'Momentum 12-1', low_vol: 'Low volatility', reversal: 'Short-term reversal' };
const paramText = (c) => Object.entries(c).map(([k, v]) => `${k} ${v}`).join(', ');

let R, cur = 0;

async function init() {
  try {
    R = await (await fetch('data/results.json')).json();
  } catch (e) {
    $('banner-t').textContent = 'Could not load data/results.json. Serve this folder over http (npm run serve) rather than opening the file directly.';
    return;
  }
  $('worlds').innerHTML = R.worlds.map((w, i) => `<button type="button" data-i="${i}" aria-pressed="${i === 0}">${w.label}</button>`).join('');
  $('worlds').addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) { cur = +b.dataset.i; drawWorld(); } });
  $('fam').addEventListener('change', drawWalkForward);
  $('sb-world').addEventListener('change', drawStudy);
  $('theme').addEventListener('click', () => {
    const root = document.documentElement;
    const dark = root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
    root.dataset.theme = dark ? 'light' : 'dark';
    drawAll();
  });
  let t; window.addEventListener('resize', () => { clearTimeout(t); t = setTimeout(drawAll, 150); });
  drawStatic();
  drawAll();
}

function drawAll() { drawWorld(); drawStudy(); drawCosts(); drawSurv(); }

function drawWorld() {
  const w = R.worlds[cur];
  [...$('worlds').children].forEach((b, i) => b.setAttribute('aria-pressed', String(i === cur)));
  const real = !w.synthetic;
  $('banner').className = `banner ${real ? 'real' : ''}`;
  $('banner-t').innerHTML = real
    ? '<b>Real NSE data.</b> Prices are exchange bhavcopy files; index membership is reconstructed from the published change history. See the limitations below.'
    : `<b>Synthetic data.</b> This market is simulated (${w.n_symbols} stocks, ${w.n_days.toLocaleString('en-US')} days, dates are a synthetic calendar), so that the true answer is known. It is a test bench for the engine, not evidence about the Indian market.`;
  $('w-desc').textContent = w.synthetic
    ? (w.signal > 0 ? 'A persistent stock-specific drift is planted (signal strength 0.4, about 0.13 rank IC for a 12-1 momentum rule). A sound backtest should find momentum and nothing else.'
      : 'No stock has any edge in this world. Any strategy that looks good here is luck, overfitting, or a bug.')
    : 'Strategies run with fixed, untuned parameters over the full history; the walk-forward panel below tunes them honestly.';
  const order = [1, 2, 3, 0]; // benchmark last so it is the neutral dotted line
  const S = order.map((i) => w.strategies[i]);
  const ds = w.dates.map(yearFrac);
  lineChart($('chart-eq'), {
    series: S.map((s) => ({ name: s.name, x: ds, y: s.equity })), xlabel: w.synthetic ? 'Year (synthetic calendar)' : 'Year', ylabel: 'Growth of 1 (after costs)',
    aria: 'Equity curves of three strategies and the equal-weight benchmark', ylog: true, yTick: (t) => (t >= 1 ? `${+t.toPrecision(2)}` : `${+t.toPrecision(2)}`),
    xTick: (t) => t.toFixed(0), tipX: TIPX(w.dates), yFmt: (y) => `${y.toFixed(2)}x`,
  });
  drawDrawdown(S, ds, w);
  const head = ['Strategy', 'Sharpe<span class="unit">95% bootstrap CI</span>', 'CAGR', 'Max drawdown', 'Calmar', 'Turnover<span class="unit">one-way, per year</span>', 'Cost drag<span class="unit">per year</span>', 'Alpha vs equal-weight<span class="unit">annual (t-stat)</span>'];
  $('tbl-stats').innerHTML = tableHtml(head, w.strategies.map((s) => {
    const x = s.stats;
    return [s.name, `${num(x.sharpe)}<span class="sub2">[${num(x.sharpe_lo)}, ${num(x.sharpe_hi)}]</span>`, pct(x.cagr), minus(pct(x.max_dd)), num(x.calmar), `${num(x.turnover_pa, 1)}x`, pct(x.cost_drag_pa, 2),
      x.alpha === undefined ? '–' : `${minus(pct(x.alpha))}<span class="sub2">(${minus(num(x.alpha_t, 1))})</span>`];
  }), 'small');
  $('tbl-eq').innerHTML = tableHtml(['Year'].concat(w.strategies.map((s) => s.name)), w.dates.map((d, i) => [d].concat(w.strategies.map((s) => s.equity[i].toFixed(3)))), 'small');
  const fam = $('fam');
  const keep = fam.value;
  fam.innerHTML = w.walk_forward.map((f) => `<option value="${f.family}">${FAM[f.family]}</option>`).join('');
  if (w.walk_forward.some((f) => f.family === keep)) fam.value = keep;
  drawWalkForward();
}

function drawDrawdown(S, ds, w) {
  lineChart($('chart-dd'), {
    series: S.map((s) => ({ name: s.name, x: ds, y: drawdown(s.equity).map((d) => d * 100) })), xlabel: w.synthetic ? 'Year (synthetic calendar)' : 'Year', ylabel: 'Drawdown from peak (%)',
    aria: 'Drawdowns of the strategies', zero: true, xTick: (t) => t.toFixed(0), tipX: TIPX(w.dates), yFmt: (y) => `${minus(y.toFixed(1))}%`, yTick: (t) => minus(t.toFixed(0)),
  });
}

function drawWalkForward() {
  const w = R.worlds[cur];
  const f = w.walk_forward.find((x) => x.family === $('fam').value) || w.walk_forward[0];
  if (!f) return;
  $('wf-desc').textContent = `${f.n_configs} parameter sets are tried. Every year the one with the best net Sharpe over the previous three years is chosen, then traded for the next year with the real portfolio carried across (switching costs are paid). Stitched out-of-sample results below; the "best in hindsight" number is what a naive grid search would have reported.`;
  const card = (l, v, h) => `<div class="card"><span class="lbl">${l}</span><span class="val">${v}</span><span class="hint">${h}</span></div>`;
  $('wf-cards').innerHTML =
    card('Out-of-sample Sharpe', num(f.oos_sharpe), `95% CI [${num(f.oos_sharpe_lo)}, ${num(f.oos_sharpe_hi)}]; equal-weight over the same dates: ${num(f.ew_sharpe_same_period)}`) +
    card('Best in hindsight', num(f.hindsight_sharpe), `${paramText(f.hindsight_best)}: picked with the full sample in view`) +
    card('Out-of-sample alpha', `${minus(pct(f.oos_alpha))}`, `t-stat ${minus(num(f.oos_alpha_t, 1))} against equal-weight members`) +
    card('Deflated Sharpe', num(f.ir_dsr), `P(skill is real) for the best of ${f.n_configs} configs, after removing market beta. Above 0.95 is convincing`);
  const ds = f.oos_dates.map(yearFrac);
  lineChart($('chart-wf'), {
    series: [{ name: `${FAM[f.family]}, walk-forward (out of sample)`, x: ds, y: f.oos_equity }, { name: 'Equal-weight members', x: ds, y: f.ew_equity }],
    xlabel: w.synthetic ? 'Year (synthetic calendar)' : 'Year', ylabel: 'Growth of 1 (after costs)', aria: 'Stitched out-of-sample equity curve against the benchmark', ylog: true,
    yTick: (t) => `${+t.toPrecision(2)}`, xTick: (t) => t.toFixed(0), tipX: TIPX(f.oos_dates), yFmt: (y) => `${y.toFixed(2)}x`,
  });
  $('tbl-folds').innerHTML = tableHtml(['Test year', 'Parameters chosen on the past', 'In-sample Sharpe', 'Out-of-sample Sharpe', 'Out-of-sample return'],
    f.folds.map((k) => [`${k.test_start.slice(0, 4)}`, paramText(k.chosen), num(k.is_sharpe), minus(num(k.oos_sharpe)), minus(pct(k.oos_return))]), 'small');
}

function drawStudy() {
  const sig = +$('sb-world').value;
  const rows = R.study.rows.filter((r) => r.signal === sig);
  const fams = ['momentum', 'low_vol', 'reversal'];
  const avg = (fam, k) => rows.reduce((s, r) => s + r[fam][k], 0) / rows.length;
  $('sb-desc').textContent = `Average over ${rows.length} simulated markets. The bars compare the Sharpe a configuration showed in the window it was chosen on with what it delivered the next year. ${sig === 0 ? 'No edge exists, so the whole gap is selection bias.' : 'The momentum edge is real and survives; the other two families have none and decay.'}`;
  barChart($('chart-sb'), {
    groups: fams.map((fam) => ({ label: FAM[fam], bars: [{ name: 'In the window it was chosen on', value: avg(fam, 'is') }, { name: 'The next year (out of sample)', value: avg(fam, 'oos') }] })),
    series: ['In the window it was chosen on', 'The next year (out of sample)'], yFmt: (v) => minus(v.toFixed(2)), ylabel: 'Mean Sharpe ratio', aria: 'In-sample versus out-of-sample Sharpe by strategy family',
  });
  $('tbl-sb').innerHTML = tableHtml(['Family', 'In-sample', 'Best in hindsight', 'Out-of-sample', 'Equal-weight', 'Deflated Sharpe'],
    fams.map((fam) => [FAM[fam], minus(num(avg(fam, 'is'))), minus(num(avg(fam, 'hindsight'))), minus(num(avg(fam, 'oos'))), num(avg(fam, 'ew')), num(avg(fam, 'dsr'))]), 'small');
}

function drawCosts() {
  const c = R.costs;
  lineChart($('chart-cs'), {
    series: [1, 2, 3, 0].map((i) => ({ name: c.series[i].name, x: c.mults, y: c.series[i].sharpe })), xlabel: 'Cost multiplier (1 = modelled schedule)', ylabel: 'Net Sharpe ratio',
    aria: 'Net Sharpe ratio against a multiplier on all trading costs', zero: true, xTick: (t) => `${t}x`, tipX: (x) => `${x}x costs`, yFmt: (y) => minus(y.toFixed(2)), yTick: (t) => minus(t.toFixed(1)),
  });
}

function drawSurv() {
  const s = R.survivorship;
  $('sv-desc').textContent = `Same strategy, same prices. The only difference: the "survivors only" run holds just the stocks that are still trading on the last day, as a naive data download would. Over ${s.rows.length} simulated markets with delistings it overstates annual return by ${pct(s.mean_gap_cagr)} on average.`;
  const ds = s.dates.map(yearFrac);
  lineChart($('chart-sv'), {
    series: [{ name: 'Point-in-time index members', x: ds, y: s.pit }, { name: 'Survivors only (biased)', x: ds, y: s.survivors }], xlabel: 'Year (synthetic calendar)', ylabel: 'Growth of 1', aria: 'Equal-weight portfolio with and without survivorship bias', ylog: true,
    yTick: (t) => `${+t.toPrecision(2)}`, xTick: (t) => t.toFixed(0), tipX: TIPX(s.dates), yFmt: (y) => `${y.toFixed(2)}x`,
  });
}

function drawStatic() {
  const L = R.leak;
  $('leak').innerHTML = `<div class="card"><span class="lbl">Honest momentum (sees data up to today)</span><span class="val">${num(L.honest_sharpe)}</span><span class="hint">Sharpe ratio</span></div>
    <div class="card"><span class="lbl">Same engine, strategy sees 21 days ahead</span><span class="val">${num(L.leaky_sharpe)}</span><span class="hint">Sharpe ratio: an obvious red flag</span></div>
    <div class="card"><span class="lbl">Engine check</span><span class="val">no change</span><span class="hint">Deleting all data after day t never changes a decision made on or before t (tested for every strategy)</span></div>`;
  const c = R.meta.costs;
  const bp = (x) => `${(x * 1e4).toFixed(2)} bp`;
  $('how').innerHTML = `
    <h3>Trading costs (delivery, NSE cash segment)</h3>
    <ul>
      <li>Securities transaction tax ${pct(c.stt, 2)} on both buy and sell; exchange transaction charge ${(c.exch_txn * 100).toFixed(5)}%; SEBI fee ₹10 per crore; stamp duty ${(c.stamp_buy * 100).toFixed(3)}% on the buy side; GST 18% on exchange and SEBI charges; depository charge ₹${c.dp_per_sell_scrip} per stock sold per day; brokerage ₹0 (a discount broker). Statutory round trip: about ${bp(R.meta.round_trip_statutory)} of traded value, before slippage.</li>
      <li>Slippage is an assumption, not a published number: ${bp(c.half_spread)} half-spread plus a square-root impact term, with trades capped at ${pct(c.max_participation, 0)} of average daily value. The cost chart above shows how sensitive results are to it.</li>
      <li>The statutory rates are today's, applied to the whole history. Exchange charges and stamp duty were different in earlier years; STT, the biggest item, was not.</li>
    </ul>
    <h3>What the engine guarantees</h3>
    <ul>
      <li>A decision at the close of day t uses data up to day t only (the strategy is handed a read-only view that stops at t) and fills at the open of day t+1.</li>
      <li>Only stocks that were Nifty 50 members on the decision date are eligible; delisted holdings are sold at their last price, so terminal losses are realised.</li>
      <li>Long-only, cash earns the risk-free rate. Delivery short selling is not available to Indian retail investors.</li>
    </ul>
    <h3>Known limitations</h3>
    <ul>
      <li>Index membership comes from a public change table whose dates for 18 of 54 rows are inferred; the "always exactly 50 members" replay catches missing and contradictory rows but cannot catch a wrong date.</li>
      <li>Returns are price returns (ordinary dividends excluded) and the benchmark is an equal-weight portfolio of members, not the official float-weighted Nifty 50 total-return index.</li>
      <li>Fractional shares, no taxes, no market holidays in the synthetic calendar, constant cost schedule, one cost-model assumption set. A strategy that survives here is not thereby profitable.</li>
    </ul>`;
}

init();
