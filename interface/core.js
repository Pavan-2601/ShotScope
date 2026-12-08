/* ShotScope core: shared state, helpers, the court drawing and the view registry. */
window.SS = (function () {
  'use strict';
  const D = window.SS_DATA;
  const COL = { blue: '#2a78d6', orange: '#eb6834', aqua: '#1baf7a', ink: '#0b0b0b', muted: '#52514e', surf: '#fcfcfb', grid: '#d9d8d3', navy: '#184f95' };
  const SEASONS = { train: 'ShuttleSet (training)', test: 'ShuttleSet22 (held-out test)' };
  const SEASON_COL = { train: COL.blue, test: COL.orange };
  const SUCC = { S2: 'won the point directly', S1: 'the shooter won the rally' };
  const KIND = { all: 'all smashes', smash: 'smash', wrist: 'wrist smash' };
  const MIN = D.minCount, THIN = D.thin;
  const S = { succ: 'S2', season: 'train', kind: 'all', tab: 'court', px: 3.05, py: 10.05, radius: 1.0, shade: 'rate', exIdx: 0, exOut: 'all', cmp: true, sel: null, hasPick: false };

  // ---------------------------------------------------------------- helpers
  const el = (p, tag, cls, html) => { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; p.appendChild(e); return e; };
  const pct = (v, d) => (100 * v).toFixed(d == null ? 0 : d) + '%';
  function wilson(k, n) { if (!n) return [0, 1]; const z = 1.96, p = k / n, den = 1 + z * z / n, c = (p + z * z / (2 * n)) / den, h = z * Math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den; return [Math.max(0, c - h), Math.min(1, c + h)]; }
  const status = n => (n < MIN ? 'hollow' : n < THIN ? 'thin' : 'ok');
  const tipEl = document.getElementById('tip');
  const tip = {
    show(html, ev) { tipEl.innerHTML = html; tipEl.style.display = 'block'; const w = tipEl.offsetWidth; let x = ev.clientX + 14, y = ev.clientY + 14; if (x + w > window.innerWidth - 8) x = ev.clientX - w - 14; tipEl.style.left = x + 'px'; tipEl.style.top = y + 'px'; },
    hide() { tipEl.style.display = 'none'; }
  };
  function seg(parent, label, opts, value, onchange) {
    const w = el(parent, 'div', 'ctl'); if (label) el(w, 'span', 'lab', label);
    const g = el(w, 'span', 'seg'); const bs = [];
    opts.forEach(o => { const b = el(g, 'button', o[0] === value ? 'on' : '', o[1]); b.type = 'button'; b.setAttribute('aria-pressed', o[0] === value); b.onclick = () => { bs.forEach(x => { x.classList.remove('on'); x.setAttribute('aria-pressed', 'false'); }); b.classList.add('on'); b.setAttribute('aria-pressed', 'true'); onchange(o[0]); }; bs.push(b); });
    return w;
  }
  function range(parent, label, min, max, step, val, fmt, oninput) {
    const w = el(parent, 'label', 'rng'); el(w, 'span', null, label); const r = el(w, 'input'); r.type = 'range'; r.min = min; r.max = max; r.step = step; r.value = val;
    const v = el(w, 'span', 'v', fmt(val)); r.oninput = () => { v.textContent = fmt(+r.value); oninput(+r.value); };
    r.setv = x => { r.value = x; v.textContent = fmt(x); }; return r;
  }
  function svgIn(parent, W, H) { return d3.select(parent).append('svg').attr('viewBox', '0 0 ' + W + ' ' + H).attr('width', '100%').style('max-width', W + 'px').style('display', 'block'); }
  function styleAxis(g) { g.selectAll('.domain').attr('stroke', COL.grid); g.selectAll('.tick line').attr('stroke', COL.grid); g.selectAll('text').attr('fill', COL.muted).style('font-size', '11px'); }
  function axes(svg, x, y, o) {
    const m = o.m, W = o.W, H = o.H;
    const gg = svg.append('g').attr('transform', 'translate(' + m.l + ',0)').call(d3.axisLeft(y).ticks(o.yt || 5).tickSize(-(W - m.l - m.r)).tickFormat('')); gg.selectAll('.domain').remove(); gg.selectAll('line').attr('stroke', '#e6e5e0');
    styleAxis(svg.append('g').attr('transform', 'translate(0,' + (H - m.b) + ')').call(d3.axisBottom(x).ticks(o.xt || 6).tickFormat(o.xfmt || null)));
    styleAxis(svg.append('g').attr('transform', 'translate(' + m.l + ',0)').call(d3.axisLeft(y).ticks(o.yt || 5).tickFormat(o.yfmt || null)));
    if (o.xl) svg.append('text').attr('x', (m.l + W - m.r) / 2).attr('y', H - 6).attr('text-anchor', 'middle').attr('fill', COL.muted).style('font-size', '12px').text(o.xl);
    if (o.yl) svg.append('text').attr('transform', 'rotate(-90)').attr('x', -(m.t + H - m.b) / 2).attr('y', 14).attr('text-anchor', 'middle').attr('fill', COL.muted).style('font-size', '12px').text(o.yl);
  }

  // ---------------------------------------------------------------- the court (horizontal: the shooter on the left, the net in the middle)
  function courtMap(W, H, pad) { const s = Math.min((W - 2 * pad) / 13.4, (H - 2 * pad) / 6.1), ox = (W - 13.4 * s) / 2, oy = (H - 6.1 * s) / 2; return { s, ox, oy, X: l => ox + l * s, Y: w => oy + w * s, P: (x, y) => [ox + y * s, oy + x * s], inv: (px, py) => [(py - oy) / s, (px - ox) / s] }; }
  function drawCourt(g, cm, labels) {
    const X = cm.X, Y = cm.Y, s = cm.s;
    g.append('rect').attr('x', X(-0.7)).attr('y', Y(-0.7)).attr('width', 14.8 * s).attr('height', 7.5 * s).attr('rx', 8).attr('fill', '#dbe7de');
    g.append('rect').attr('x', X(0)).attr('y', Y(0)).attr('width', 13.4 * s).attr('height', 6.1 * s).attr('fill', '#a7cfb3');
    g.append('rect').attr('x', X(0)).attr('y', Y(0)).attr('width', 6.7 * s).attr('height', 6.1 * s).attr('fill', '#000').attr('opacity', 0.06);
    const L = (a, b, c, d, w) => g.append('line').attr('x1', X(a)).attr('y1', Y(b)).attr('x2', X(c)).attr('y2', Y(d)).attr('stroke', '#fff').attr('stroke-width', w || 2.2).attr('stroke-linecap', 'square');
    g.append('rect').attr('x', X(0)).attr('y', Y(0)).attr('width', 13.4 * s).attr('height', 6.1 * s).attr('fill', 'none').attr('stroke', '#fff').attr('stroke-width', 2.4);
    L(0, 0.46, 13.4, 0.46); L(0, 5.64, 13.4, 5.64); L(4.72, 0, 4.72, 6.1); L(8.68, 0, 8.68, 6.1); L(0.76, 0, 0.76, 6.1); L(12.64, 0, 12.64, 6.1); L(0, 3.05, 4.72, 3.05); L(8.68, 3.05, 13.4, 3.05);
    g.append('line').attr('x1', X(6.7)).attr('y1', Y(-0.35)).attr('x2', X(6.7)).attr('y2', Y(6.45)).attr('stroke', '#2b2b2b').attr('stroke-width', 3.2);
    g.append('circle').attr('cx', X(6.7)).attr('cy', Y(-0.35)).attr('r', 3.5).attr('fill', '#2b2b2b'); g.append('circle').attr('cx', X(6.7)).attr('cy', Y(6.45)).attr('r', 3.5).attr('fill', '#2b2b2b');
    if (labels !== false) {
      g.append('text').attr('x', X(3.35)).attr('y', Y(-0.3)).attr('text-anchor', 'middle').attr('fill', COL.muted).style('font-size', '11px').text("shooter's half");
      g.append('text').attr('x', X(10.05)).attr('y', Y(-0.3)).attr('text-anchor', 'middle').attr('fill', COL.muted).style('font-size', '11px').text("opponent's half");
      g.append('text').attr('x', X(6.7)).attr('y', Y(6.45) + 14).attr('text-anchor', 'middle').attr('fill', COL.muted).style('font-size', '11px').text('net');
    }
  }
  function opponentLinesOnTop(g, cm) {
    const X = cm.X, Y = cm.Y;
    [[6.7, 0, 6.7, 6.1], [8.68, 0, 8.68, 6.1], [12.64, 0, 12.64, 6.1], [8.68, 3.05, 13.4, 3.05], [6.7, 0.46, 13.4, 0.46], [6.7, 5.64, 13.4, 5.64]].forEach(l => g.append('line').attr('x1', X(l[0])).attr('y1', Y(l[1])).attr('x2', X(l[2])).attr('y2', Y(l[3])).attr('stroke', '#fff').attr('stroke-width', 1.6).attr('opacity', 0.9).style('pointer-events', 'none'));
    g.append('rect').attr('x', X(6.7)).attr('y', Y(0)).attr('width', 6.7 * cm.s).attr('height', 6.1 * cm.s).attr('fill', 'none').attr('stroke', '#fff').attr('stroke-width', 2.4).style('pointer-events', 'none');
    g.append('line').attr('x1', X(6.7)).attr('y1', Y(-0.35)).attr('x2', X(6.7)).attr('y2', Y(6.45)).attr('stroke', '#2b2b2b').attr('stroke-width', 3.2).style('pointer-events', 'none');
  }
  const rateScale = vmax => d3.scaleLinear().domain([0, vmax * 0.5, vmax]).range(['#eef4fc', '#6da7ec', '#184f95']).clamp(true);
  function colorKey(g, cm, scale, vmax, label, fmt) {
    const kx = cm.X(0.9), ky = cm.Y(4.9), kw = 170, id = 'gr' + Math.random().toString(36).slice(2, 7);   // inside the (unused) shooter's half
    const defs = g.append('defs'), lg = defs.append('linearGradient').attr('id', id);
    [0, 0.5, 1].forEach(t => lg.append('stop').attr('offset', t).attr('stop-color', scale(t * vmax)));
    g.append('text').attr('x', kx).attr('y', ky - 6).attr('fill', COL.ink).style('font-size', '11px').text(label);
    g.append('rect').attr('x', kx).attr('y', ky).attr('width', kw).attr('height', 9).attr('fill', 'url(#' + id + ')').attr('stroke', COL.grid);
    g.append('text').attr('x', kx).attr('y', ky + 22).attr('fill', COL.ink).style('font-size', '11px').text('0');
    g.append('text').attr('x', kx + kw).attr('y', ky + 22).attr('text-anchor', 'end').attr('fill', COL.ink).style('font-size', '11px').text(fmt(vmax));
  }

  // ---------------------------------------------------------------- data accessors
  const grid = () => D.grid[S.season][S.kind][S.succ];
  const clusterRows = (season) => D.clusters.stats[season || S.season][S.kind];
  const meta = {}; D.clusters.meta.forEach(m => { meta[m.cluster] = m; });
  function cstat(row) { // normalised cluster numbers for the chosen success definition
    if (S.succ === 'S2') return { n: row.s2_n, k: row.won, rate: row.s2, lo: row.s2_lo, hi: row.s2_hi };
    const k = row.s1_n ? Math.round(row.s1 * row.s1_n) : 0; return { n: row.s1_n, k, rate: row.s1, lo: row.s1_lo, hi: row.s1_hi };
  }
  function aggregate(px, py, r) { // all cells whose centre is within r of the chosen opponent position
    const G = grid(), res = { n: 0, k: 0, np: 0, sp: 0 };
    for (let i = 0; i < D.nx; i++) for (let j = 0; j < D.ny; j++) {
      const cx = (i + 0.5) * D.cell, cy = D.y0 + (j + 0.5) * D.cell, q = i * D.ny + j;
      if (Math.hypot(cx - px, cy - py) <= r) { res.n += G.n[q]; res.k += G.k[q]; res.np += G.np[q]; res.sp += G.sp[q]; }
    }
    return res;
  }
  function overallRate() { const G = grid(); const n = d3.sum(G.n), k = d3.sum(G.k); return { n, k, rate: n ? k / n : 0 }; }

  const views = [];                                  // [id, label, render function, which global settings apply]
  const SS = { D, COL, SEASONS, SEASON_COL, SUCC, KIND, MIN, THIN, S, el, pct, wilson, status, tip, seg, range, svgIn, styleAxis, axes, courtMap, drawCourt, opponentLinesOnTop, rateScale, colorKey, grid, clusterRows, meta, cstat, aggregate, overallRate, views, render: () => {} };
  SS.register = (id, label, fn, globals) => views.push([id, label, fn, globals || []]);
  return SS;
})();
