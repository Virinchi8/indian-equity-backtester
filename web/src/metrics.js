// Port of backtester/metrics.py (the parts the dashboard shows).  Checked against Python in tests/.
export const ANN = 252;

export const mean = (a) => a.reduce((s, x) => s + x, 0) / a.length;
export const std = (a) => {
  const m = mean(a);
  return Math.sqrt(a.reduce((s, x) => s + (x - m) ** 2, 0) / (a.length - 1));
};
export const returns = (eq) => eq.slice(1).map((e, i) => e / eq[i] - 1);
const dailyRf = (rf) => (1 + rf) ** (1 / ANN) - 1;

export function sharpe(r, rf = 0) {
  const d = dailyRf(rf), ex = r.map((x) => x - d), sd = std(ex);
  return sd > 1e-12 ? (mean(ex) / sd) * Math.sqrt(ANN) : NaN;
}

export function sortino(r, rf = 0) {
  const d = dailyRf(rf), ex = r.map((x) => x - d);
  const dd = Math.sqrt(mean(ex.map((x) => Math.min(x, 0) ** 2)));
  return dd > 0 ? (mean(ex) / dd) * Math.sqrt(ANN) : NaN;
}

export function drawdown(eq) {
  let peak = -Infinity;
  return eq.map((e) => { peak = Math.max(peak, e); return e / peak - 1; });
}

export const maxDrawdown = (eq) => Math.min(...drawdown(eq));
export const cagr = (eq) => (eq.length > 1 && eq[0] > 0 ? (eq[eq.length - 1] / eq[0]) ** (ANN / (eq.length - 1)) - 1 : NaN);
export const calmar = (eq) => { const dd = maxDrawdown(eq); return dd < 0 ? cagr(eq) / Math.abs(dd) : NaN; };
