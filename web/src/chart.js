// Chart helpers (SVG, no dependencies): line chart with a hover crosshair + tooltip, grouped bar chart, HTML table.
const STYLE = [
  { color: 'var(--s1)', dash: '' }, { color: 'var(--s2)', dash: '7 4' }, { color: 'var(--s3)', dash: '9 3 2 3' }, { color: 'var(--text)', dash: '2 4' },
];
export const STYLES = STYLE;
const nice = (a, b, n) => {
  const raw = (b - a) / n, mag = 10 ** Math.floor(Math.log10(raw)), nm = raw / mag;
  const step = (nm < 1.5 ? 1 : nm < 3.5 ? 2 : nm < 7.5 ? 5 : 10) * mag, out = [];
  for (let t = Math.ceil(a / step - 1e-9) * step; t <= b + step * 1e-9; t += step) out.push(t);
  return { out, dec: Math.max(0, -Math.floor(Math.log10(step) + 1e-9)) };
};

const tip = () => document.getElementById('tip');

/**
 * o: { series:[{name, x[], y[]}], xlabel, ylabel, aria, tipX(x), yFmt(y), yTick(t), xTick(t), zero, ylog }
 * Colour/dash by series order (first three coloured, fourth neutral dotted); legend always shown.
 */
export function lineChart(host, o) {
  const W = Math.max(320, host.clientWidth || 700), narrow = W < 560, H = narrow ? 290 : 340;
  const M = { l: 62, r: 14, t: 10, b: 44 };
  const pw = W - M.l - M.r, ph = H - M.t - M.b;
  const pts = (s) => s.x.map((x, i) => [x, s.y[i]]).filter(([x, y]) => Number.isFinite(x) && Number.isFinite(y) && (!o.ylog || y > 0));
  const all = o.series.flatMap(pts);
  if (all.length < 2) { host.innerHTML = '<p class="note">No data to draw.</p>'; return; }
  const ty = (v) => (o.ylog ? Math.log10(v) : v);
  const x0 = Math.min(...all.map((p) => p[0])), x1 = Math.max(...all.map((p) => p[0]));
  let y0 = Math.min(...all.map((p) => ty(p[1]))), y1 = Math.max(...all.map((p) => ty(p[1])));
  if (o.zero) { y0 = Math.min(y0, 0); y1 = Math.max(y1, 0); }
  const pad = (y1 - y0) * 0.06 || 0.5; y0 -= pad; y1 += pad;
  const sx = (v) => M.l + ((v - x0) / (x1 - x0 || 1)) * pw, sy = (v) => M.t + (1 - (ty(v) - y0) / (y1 - y0)) * ph;
  let svg = `<svg class="plot" viewBox="0 0 ${W} ${H}" role="img" aria-label="${o.aria}"><defs><clipPath id="clip-${host.id}"><rect x="${M.l}" y="${M.t}" width="${pw}" height="${ph}"/></clipPath></defs>`;
  if (o.ylog) {
    const lo = Math.floor(y0), hi = Math.ceil(y1);
    const marks = []; for (let e = lo; e <= hi; e++) for (const k of [1, 2, 5]) marks.push(k * 10 ** e);
    for (const v of marks) if (ty(v) >= y0 && ty(v) <= y1) svg += `<line class="grid-l" x1="${M.l}" x2="${W - M.r}" y1="${sy(v)}" y2="${sy(v)}"/><text class="axis-t" x="${M.l - 8}" y="${sy(v) + 4}" text-anchor="end">${(o.yTick || ((t) => t))(v)}</text>`;
  } else {
    const yt = nice(y0, y1, 6);
    for (const t of yt.out) {
      const yy = M.t + (1 - (t - y0) / (y1 - y0)) * ph;
      svg += `<line class="grid-l" x1="${M.l}" x2="${W - M.r}" y1="${yy}" y2="${yy}"/><text class="axis-t" x="${M.l - 8}" y="${yy + 4}" text-anchor="end">${o.yTick ? o.yTick(t) : t.toFixed(yt.dec)}</text>`;
    }
  }
  const xt = nice(x0, x1, narrow ? 5 : 8);
  for (const t of xt.out) svg += `<line class="grid-l" x1="${sx(t)}" x2="${sx(t)}" y1="${M.t}" y2="${M.t + ph}"/><text class="axis-t" x="${sx(t)}" y="${H - M.b + 18}" text-anchor="middle">${o.xTick ? o.xTick(t) : t.toFixed(xt.dec)}</text>`;
  if (o.zero && !o.ylog) svg += `<line class="axis-l" x1="${M.l}" x2="${W - M.r}" y1="${sy(0)}" y2="${sy(0)}"/>`;
  svg += `<line class="axis-l" x1="${M.l}" x2="${W - M.r}" y1="${M.t + ph}" y2="${M.t + ph}"/>`;
  svg += `<text class="axis-t" x="${M.l + pw / 2}" y="${H - 6}" text-anchor="middle">${o.xlabel}</text>`;
  svg += `<text class="axis-t" transform="translate(14 ${M.t + ph / 2}) rotate(-90)" text-anchor="middle">${o.ylabel}</text>`;
  svg += '<g clip-path="url(#clip-' + host.id + ')">';
  o.series.forEach((s, i) => {
    const p = pts(s); if (p.length < 2) return;
    const st = STYLE[i % STYLE.length]; s._st = st;
    svg += `<polyline points="${p.map(([x, y]) => `${sx(x).toFixed(1)},${sy(y).toFixed(1)}`).join(' ')}" fill="none" style="stroke:${st.color};stroke-width:2;stroke-linejoin:round;stroke-dasharray:${st.dash}"/>`;
    if (p.length <= 14) for (const [x, y] of p) svg += `<circle cx="${sx(x).toFixed(1)}" cy="${sy(y).toFixed(1)}" r="4" style="fill:${st.color};stroke:var(--surface);stroke-width:1"/>`;
  });
  svg += '</g>';
  svg += `<g id="hov-${host.id}" style="display:none"><line id="hl-${host.id}" y1="${M.t}" y2="${M.t + ph}" style="stroke:var(--text-2);stroke-width:1"/></g>`;
  svg += `<rect id="hit-${host.id}" x="${M.l}" y="${M.t}" width="${pw}" height="${ph}" fill="transparent"/></svg>`;
  const lg = (s) => `<span><svg class="ln" viewBox="0 0 28 10" aria-hidden="true"><line x1="0" y1="5" x2="28" y2="5" style="stroke:${s._st.color};stroke-width:2;stroke-dasharray:${s._st.dash}"/></svg>${s.name}</span>`;
  host.innerHTML = `<div class="legend">${o.series.filter((s) => s._st).map(lg).join('')}</div>${svg}`;
  const el = host.querySelector('svg.plot'), hov = el.querySelector(`#hov-${host.id}`), hl = el.querySelector(`#hl-${host.id}`), hit = el.querySelector(`#hit-${host.id}`);
  const xs = [...new Set(o.series.flatMap((s) => pts(s).map((p) => p[0])))].sort((a, b) => a - b);
  const dots = [];
  const move = (ev) => {
    const b = el.getBoundingClientRect(), px = ((ev.clientX - b.left) / b.width) * W;
    let best = xs[0]; for (const x of xs) if (Math.abs(sx(x) - px) < Math.abs(sx(best) - px)) best = x;
    hov.style.display = ''; hl.setAttribute('x1', sx(best)); hl.setAttribute('x2', sx(best));
    dots.splice(0).forEach((d) => d.remove());
    let html = `<b>${o.tipX(best)}</b>`;
    for (const s of o.series) {
      const q = pts(s).find((pp) => pp[0] === best); if (!q || !s._st) continue;
      html += `<div><i style="background:${s._st.color}"></i>${s.name}: ${o.yFmt(q[1])}</div>`;
      const c = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
      c.setAttribute('cx', sx(best)); c.setAttribute('cy', sy(q[1])); c.setAttribute('r', 4.5);
      c.setAttribute('style', `fill:${s._st.color};stroke:var(--surface);stroke-width:2`);
      hov.appendChild(c); dots.push(c);
    }
    const t = tip(); t.hidden = false; t.innerHTML = html;
    t.style.left = `${Math.min(window.innerWidth - t.offsetWidth - 8, ev.clientX + 14)}px`;
    t.style.top = `${Math.max(8, ev.clientY - 20 - t.offsetHeight)}px`;
  };
  hit.addEventListener('pointermove', move); hit.addEventListener('pointerdown', move);
  hit.addEventListener('pointerleave', () => { hov.style.display = 'none'; tip().hidden = true; });
}

/** o: { groups:[{label, bars:[{name, value}]}], series:[names], yFmt, aria, ylabel } - bars coloured by series order. */
export function barChart(host, o) {
  const W = Math.max(320, host.clientWidth || 700), H = 300, M = { l: 56, r: 12, t: 14, b: 40 };
  const pw = W - M.l - M.r, ph = H - M.t - M.b;
  const vals = o.groups.flatMap((g) => g.bars.map((b) => b.value)).filter(Number.isFinite);
  let y0 = Math.min(0, ...vals), y1 = Math.max(0, ...vals);
  const pad = (y1 - y0) * 0.12 || 0.5; if (y1 > 0) y1 += pad; if (y0 < 0) y0 -= pad;
  const sy = (v) => M.t + (1 - (v - y0) / (y1 - y0)) * ph;
  let svg = `<svg class="plot bars" viewBox="0 0 ${W} ${H}" role="img" aria-label="${o.aria}">`;
  for (const t of nice(y0, y1, 5).out) svg += `<line class="grid-l" x1="${M.l}" x2="${W - M.r}" y1="${sy(t)}" y2="${sy(t)}"/><text class="axis-t" x="${M.l - 8}" y="${sy(t) + 4}" text-anchor="end">${o.yFmt(t)}</text>`;
  svg += `<line class="axis-l" x1="${M.l}" x2="${W - M.r}" y1="${sy(0)}" y2="${sy(0)}"/>`;
  svg += `<text class="axis-t" transform="translate(14 ${M.t + ph / 2}) rotate(-90)" text-anchor="middle">${o.ylabel}</text>`;
  const gw = pw / o.groups.length, nb = o.series.length, bw = Math.min(46, (gw * 0.7) / nb);
  o.groups.forEach((g, gi) => {
    const cx = M.l + gw * (gi + 0.5);
    g.bars.forEach((b, bi) => {
      if (!Number.isFinite(b.value)) return;
      const st = STYLE[bi % 3], x = cx - (nb * bw) / 2 + bi * bw, top = Math.min(sy(b.value), sy(0)), h = Math.abs(sy(b.value) - sy(0));
      svg += `<rect x="${x + 1}" y="${top}" width="${bw - 2}" height="${Math.max(h, 1)}" rx="3" style="fill:${st.color}"><title>${g.label} · ${b.name}: ${o.yFmt(b.value)}</title></rect>`;
      svg += `<text x="${x + bw / 2}" y="${b.value >= 0 ? top - 4 : top + h + 13}" text-anchor="middle" style="fill:var(--text)">${o.yFmt(b.value)}</text>`;
    });
    svg += `<text class="axis-t" x="${cx}" y="${H - 14}" text-anchor="middle">${g.label}</text>`;
  });
  svg += '</svg>';
  const lg = o.series.map((n, i) => `<span><i class="sw" style="background:${STYLE[i % 3].color}"></i>${n}</span>`).join('');
  host.innerHTML = `<div class="legend">${lg}</div>${svg}`;
}

export const tableHtml = (head, rows, cls = '') => `<table class="tbl ${cls}"><thead><tr>${head.map((h, i) => `<th scope="col"${i ? ' class="num"' : ''}>${h}</th>`).join('')}</tr></thead><tbody>${rows.map((r) => `<tr>${r.map((c, i) => (i ? `<td class="num">${c}</td>` : `<td>${c}</td>`)).join('')}</tr>`).join('')}</tbody></table>`;
