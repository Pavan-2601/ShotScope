/* ShotScope: the exploration views (court, evidence, reach, calibration, about) and the shot-cluster map. */
(function () {
  'use strict';
  const { D, COL, SEASONS, SEASON_COL, SUCC, KIND, MIN, THIN, S, el, pct, wilson, status, tip, seg, range, svgIn, styleAxis, axes, courtMap, drawCourt, opponentLinesOnTop, rateScale, colorKey, grid, clusterRows, meta, cstat, aggregate, overallRate } = SS;

  // ---------------------------------------------------------------- view 1: court
  function viewCourt(root) {
    const card = el(root, 'div', 'card');
    el(card, 'h2', null, 'Court view: pick where the opponent stands');
    el(card, 'p', 'note', 'Click the opponent’s half to choose a position; the circle shows which smashes are counted. Cells are shaded by the share of smashes where ' + SUCC[S.succ] + '. Dashed empty cells have fewer than ' + MIN + ' smashes, so no rate is shown.');
    const row = el(card, 'div', 'row');
    range(row, 'Circle radius', 0.5, 3, 0.25, S.radius, v => v.toFixed(2) + ' m', v => { S.radius = v; draw(); });
    seg(row, 'Shade by', [['rate', 'rate'], ['n', 'number of smashes']], S.shade, v => { S.shade = v; draw(); });
    const W = 900, H = 410, svg = svgIn(card, W, H), cm = courtMap(W, H, 36);
    const g0 = svg.append('g'); drawCourt(g0, cm); const gc = svg.append('g'), gs = svg.append('g'), gl = svg.append('g');
    const lower = el(root, 'div', 'flex'), info = el(lower, 'div', 'card'), cur = el(lower, 'div', 'card');
    const infoBody = el(info, 'div'), curSvg = svgIn(cur, 440, 270);
    el(cur, 'p', 'note', 'How the rate changes as the circle grows around the chosen position.');

    function draw() {
      const G = grid(), ov = overallRate();
      gc.selectAll('*').remove(); gs.selectAll('*').remove(); gl.selectAll('*').remove();
      let vmax = 0; for (let q = 0; q < G.n.length; q++) if (G.n[q] >= MIN) vmax = Math.max(vmax, S.shade === 'rate' ? G.k[q] / G.n[q] : G.n[q]);
      vmax = Math.max(vmax, S.shade === 'rate' ? 0.25 : 10); const scale = rateScale(vmax);
      for (let i = 0; i < D.nx; i++) for (let j = 0; j < D.ny; j++) {
        const x0 = i * D.cell, y0 = D.y0 + j * D.cell; if (x0 >= 6.1 || y0 >= 13.4) continue;
        const x1 = Math.min(x0 + D.cell, 6.1), y1 = Math.min(y0 + D.cell, 13.4), q = i * D.ny + j, n = G.n[q], k = G.k[q], st = status(n);
        const a = cm.P(x0, y0), b = cm.P(x1, y1), w = b[0] - a[0], h = b[1] - a[1], v = S.shade === 'rate' ? (n ? k / n : 0) : n;
        gc.append('rect').attr('x', a[0] + 0.5).attr('y', a[1] + 0.5).attr('width', Math.max(0, w - 1)).attr('height', Math.max(0, h - 1)).attr('rx', 2)
          .attr('fill', st === 'hollow' ? 'none' : scale(v)).attr('opacity', st === 'thin' ? 0.62 : 0.94).attr('stroke', st === 'hollow' ? (n ? COL.muted : 'none') : '#fff').attr('stroke-width', st === 'hollow' ? 0.9 : 0.6).attr('stroke-dasharray', st === 'hollow' ? '3 2' : null);
        gc.append('rect').attr('x', a[0]).attr('y', a[1]).attr('width', w).attr('height', h).attr('fill', 'transparent').on('mousemove', ev => {
          const ci = wilson(k, n); tip.show('<b>' + n + ' smashes</b> with the opponent here (' + x0.toFixed(1) + '–' + x1.toFixed(1) + ' m across, ' + y0.toFixed(1) + '–' + y1.toFixed(1) + ' m deep)' + (st === 'hollow' ? '<br><i>fewer than ' + MIN + ': no rate shown</i>' : '<br>' + k + ' = ' + pct(k / n, 1) + ' (95% interval ' + pct(ci[0]) + ' to ' + pct(ci[1]) + ')' + (st === 'thin' ? '<br><i>thin evidence</i>' : '')), ev);
        }).on('mouseleave', tip.hide).on('click', ev => pick(ev));
        if (Math.min(w, h) > 26 && n > 0) gc.append('text').attr('x', a[0] + w / 2).attr('y', a[1] + h / 2 + 4).attr('text-anchor', 'middle').style('pointer-events', 'none').style('font-size', '10.5px').style('font-weight', 700)
          .attr('fill', st === 'hollow' ? COL.muted : v > vmax * 0.55 ? '#fff' : COL.ink).text(st === 'hollow' ? 'n=' + n : S.shade === 'rate' ? pct(k / n) : n);
      }
      opponentLinesOnTop(gl, cm);
      colorKey(gl, cm, scale, vmax, S.shade === 'rate' ? 'share where ' + SUCC[S.succ] : 'smashes per cell', v => S.shade === 'rate' ? pct(v) : Math.round(v));
      // the chosen position
      if (S.hasPick) {
        const c = cm.P(S.px, S.py);
        gs.append('circle').attr('cx', c[0]).attr('cy', c[1]).attr('r', S.radius * cm.s).attr('fill', COL.orange).attr('fill-opacity', 0.12).attr('stroke', COL.orange).attr('stroke-width', 2).attr('stroke-dasharray', '6 4').style('pointer-events', 'none');
        gs.append('circle').attr('cx', c[0]).attr('cy', c[1]).attr('r', 6).attr('fill', COL.orange).attr('stroke', '#fff').attr('stroke-width', 2).style('pointer-events', 'none');
      } else gs.append('text').attr('x', cm.X(10.05)).attr('y', cm.Y(3.05)).attr('text-anchor', 'middle').attr('fill', COL.ink).style('font-size', '13px').style('font-weight', 600).attr('opacity', 0.0).text('');
      info_();
      curve_(ov);
    }
    function pick(ev) {
      const r = svg.node().getBoundingClientRect(), sx = W / r.width, [x, y] = cm.inv((ev.clientX - r.left) * sx, (ev.clientY - r.top) * sx);
      if (y < D.y0 || y > 13.4 || x < 0 || x > 6.1) return; S.px = x; S.py = y; S.hasPick = true; draw();
    }
    function info_() {
      infoBody.innerHTML = ''; const ov = overallRate();
      el(infoBody, 'h2', null, 'Around the chosen position');
      if (!S.hasPick) { el(infoBody, 'p', 'note', 'Click anywhere on the opponent’s half (right side of the court).'); const kv = el(infoBody, 'dl', 'kv'); el(kv, 'dt', null, 'Season'); el(kv, 'dd', null, SEASONS[S.season]); el(kv, 'dt', null, 'Overall rate'); el(kv, 'dd', null, pct(ov.rate, 1) + ' of ' + ov.n.toLocaleString() + ' smashes'); return; }
      const a = aggregate(S.px, S.py, S.radius), st = status(a.n), ci = wilson(a.k, a.n);
      el(infoBody, 'p', 'note', 'Opponent near ' + S.px.toFixed(1) + ' m across, ' + S.py.toFixed(1) + ' m deep, within ' + S.radius.toFixed(2) + ' m');
      if (st === 'hollow') { el(infoBody, 'div', 'warn', 'Only <b>' + a.n + '</b> smashes here (fewer than ' + MIN + '): no rate is shown. Increase the radius.'); }
      else { el(infoBody, 'div', 'big', pct(a.k / a.n, 1)); el(infoBody, 'p', 'note', a.k + ' of ' + a.n + ' smashes: ' + SUCC[S.succ] + '. 95% interval ' + pct(ci[0], 1) + ' to ' + pct(ci[1], 1) + (st === 'thin' ? ' (thin evidence)' : '') + '.'); }
      const kv = el(infoBody, 'dl', 'kv');
      el(kv, 'dt', null, 'Whole season'); el(kv, 'dd', null, pct(ov.rate, 1) + ' (' + ov.n.toLocaleString() + ' smashes)');
      if (st !== 'hollow') { const diff = a.k / a.n - ov.rate; el(kv, 'dt', null, 'Compared with it'); el(kv, 'dd', null, (diff >= 0 ? '+' : '') + (100 * diff).toFixed(1) + ' points'); }
      if (S.succ === 'S2' && a.np >= MIN) { el(kv, 'dt', null, 'Model’s average'); el(kv, 'dd', null, pct(a.sp / a.np, 1) + (S.season === 'train' ? ' (out of fold)' : ' (frozen model)')); }
      else if (S.succ === 'S1') { el(kv, 'dt', null, 'Model'); el(kv, 'dd', null, 'none for this success definition'); }
    }
    function curve_(ov) {
      curSvg.selectAll('*').remove(); const W2 = 440, H2 = 270, m = { l: 48, r: 14, t: 14, b: 40 };
      if (!S.hasPick) { curSvg.append('text').attr('x', W2 / 2).attr('y', H2 / 2).attr('text-anchor', 'middle').attr('fill', COL.muted).text('choose a position first'); return; }
      const rs = d3.range(0.5, 3.01, 0.25), pts = rs.map(r => { const a = aggregate(S.px, S.py, r), ci = wilson(a.k, a.n); return { r, n: a.n, k: a.k, rate: a.n ? a.k / a.n : null, lo: ci[0], hi: ci[1], st: status(a.n) }; });
      const ok = pts.filter(p => p.st !== 'hollow'), ymax = Math.max(0.3, d3.max(ok, p => p.hi) || 0.3);
      const x = d3.scaleLinear().domain([0.5, 3]).range([m.l, W2 - m.r]), y = d3.scaleLinear().domain([0, ymax]).range([H2 - m.b, m.t]);
      axes(curSvg, x, y, { W: W2, H: H2, m, xl: 'circle radius (m)', yl: 'rate', yfmt: d3.format('.0%') });
      curSvg.append('line').attr('x1', m.l).attr('x2', W2 - m.r).attr('y1', y(ov.rate)).attr('y2', y(ov.rate)).attr('stroke', COL.muted).attr('stroke-dasharray', '3 3');
      curSvg.append('path').datum(ok).attr('fill', COL.blue).attr('opacity', 0.15).attr('d', d3.area().x(p => x(p.r)).y0(p => y(p.lo)).y1(p => y(p.hi)));
      curSvg.append('path').datum(ok).attr('fill', 'none').attr('stroke', COL.blue).attr('stroke-width', 2.2).attr('d', d3.line().x(p => x(p.r)).y(p => y(p.rate)));
      pts.forEach(p => curSvg.append('circle').attr('cx', x(p.r)).attr('cy', p.st === 'hollow' ? y(0) : y(p.rate)).attr('r', Math.abs(p.r - S.radius) < 1e-6 ? 6.5 : 4).attr('fill', p.st === 'hollow' ? COL.surf : COL.blue).attr('stroke', p.st === 'hollow' ? COL.muted : COL.surf).attr('stroke-width', 1.5)
        .on('mousemove', ev => tip.show('<b>radius ' + p.r.toFixed(2) + ' m</b><br>' + p.n + ' smashes' + (p.st === 'hollow' ? ' (hollow: no rate)' : '<br>' + p.k + ' = ' + pct(p.rate, 1) + ' (' + pct(p.lo) + ' to ' + pct(p.hi) + ')'), ev)).on('mouseleave', tip.hide));
      curSvg.append('line').attr('x1', x(S.radius)).attr('x2', x(S.radius)).attr('y1', m.t).attr('y2', H2 - m.b).attr('stroke', COL.orange).attr('stroke-dasharray', '4 3');
    }
    draw();
  }

  // ---------------------------------------------------------------- view 2: evidence
  function viewEvidence(root) {
    const card = el(root, 'div', 'card');
    el(card, 'h2', null, 'Evidence view: how much data is behind each number');
    el(card, 'p', 'note', 'Each row is a shot cluster (where the smash was hit from and where it went). Bars show the number of smashes, with guides at ' + MIN + ' and ' + THIN + '; dots show the rate with its 95% interval. Rows under ' + MIN + ' smashes are hollow with their count and no rate.');
    const rows = clusterRows().map(r => ({ r, s: cstat(r) })).sort((a, b) => b.s.n - a.s.n), W = 900, rh = 25, H = 52 + rows.length * rh, m = { l: 250, t: 30, b: 24 };
    const svg = svgIn(card, W, H), nmax = d3.max(rows, d => d.s.n) || 1, xb = d3.scaleLinear().domain([0, nmax]).range([m.l, m.l + 250]), xr = d3.scaleLinear().domain([0, Math.max(0.4, d3.max(rows, d => d.s.hi || 0))]).range([m.l + 330, W - 20]);
    svg.append('text').attr('x', m.l).attr('y', 16).attr('fill', COL.muted).style('font-size', '12px').text('smashes (' + SEASONS[S.season] + ')'); svg.append('text').attr('x', m.l + 330).attr('y', 16).attr('fill', COL.muted).style('font-size', '12px').text('share where ' + SUCC[S.succ]);
    [MIN, THIN].forEach(v => { if (v < nmax) { svg.append('line').attr('x1', xb(v)).attr('x2', xb(v)).attr('y1', m.t).attr('y2', H - m.b).attr('stroke', COL.muted).attr('stroke-dasharray', '3 3'); svg.append('text').attr('x', xb(v)).attr('y', H - 8).attr('text-anchor', 'middle').attr('fill', COL.muted).style('font-size', '10px').text(v); } });
    styleAxis(svg.append('g').attr('transform', 'translate(0,' + (m.t + rows.length * rh) + ')').call(d3.axisBottom(xr).ticks(5).tickFormat(d3.format('.0%'))).attr('transform', 'translate(0,' + (H - m.b) + ')'));
    rows.forEach((d, i) => {
      const y = m.t + 8 + i * rh, st = status(d.s.n), nm = d.r.cluster;
      svg.append('text').attr('x', m.l - 8).attr('y', y + 4).attr('text-anchor', 'end').attr('fill', COL.ink).style('font-size', '12px').text(nm);
      svg.append('rect').attr('x', m.l).attr('y', y - 7).attr('width', Math.max(1, xb(d.s.n) - m.l)).attr('height', 14).attr('rx', 2).attr('fill', st === 'hollow' ? 'none' : st === 'thin' ? '#b7d3f6' : '#6da7ec').attr('stroke', st === 'hollow' ? COL.muted : 'none').attr('stroke-dasharray', st === 'hollow' ? '3 2' : null);
      svg.append('text').attr('x', xb(d.s.n) + 5).attr('y', y + 4).attr('fill', COL.muted).style('font-size', '11px').text(d.s.n);
      if (st !== 'hollow') { svg.append('line').attr('x1', xr(d.s.lo)).attr('x2', xr(d.s.hi)).attr('y1', y).attr('y2', y).attr('stroke', COL.blue).attr('stroke-width', 2.4).attr('stroke-linecap', 'round'); svg.append('circle').attr('cx', xr(d.s.rate)).attr('cy', y).attr('r', 5).attr('fill', st === 'thin' ? COL.surf : COL.blue).attr('stroke', COL.blue).attr('stroke-width', 2); }
      else svg.append('text').attr('x', xr(0)).attr('y', y + 4).attr('fill', COL.muted).style('font-size', '11px').text('n=' + d.s.n + ', no rate');
      svg.append('rect').attr('x', 0).attr('y', y - 11).attr('width', W).attr('height', rh).attr('fill', 'transparent').on('mousemove', ev => tip.show('<b>' + nm + '</b> (' + meta[nm].direction + ')<br>' + d.s.n + ' smashes' + (st === 'hollow' ? '<br>fewer than ' + MIN + ': no rate' : '<br>' + d.s.k + ' = ' + pct(d.s.rate, 1) + ' (95% interval ' + pct(d.s.lo, 1) + ' to ' + pct(d.s.hi, 1) + ')' + (st === 'thin' ? '<br>thin evidence' : '')), ev)).on('mouseleave', tip.hide);
    });
    // coverage of the court
    const c2 = el(root, 'div', 'card');
    el(c2, 'h2', null, 'How much of the court does the data support?');
    el(c2, 'p', 'note', 'The opponent’s half is cut into square cells of different sizes. Each bar shows how many cells have enough smashes to show a rate. Coarser cells are better supported but say less about where the opponent stood.');
    const G = grid(), sizes = [0.5, 1, 1.5, 2], cats = [['ok', COL.navy, 'at least ' + THIN], ['thin', '#6da7ec', MIN + ' to ' + (THIN - 1)], ['low', '#f0c9b8', '1 to ' + (MIN - 1)], ['none', '#e6e5e0', 'no']];
    const cov = sizes.map(sz => { const f = Math.round(sz / D.cell), nxx = Math.ceil(6.1 / sz), nyy = Math.ceil(6.7 / sz), c = { ok: 0, thin: 0, low: 0, none: 0 };
      for (let a = 0; a < nxx; a++) for (let b = 0; b < nyy; b++) { let n = 0; for (let i = a * f; i < (a + 1) * f && i < D.nx; i++) for (let j = b * f; j < (b + 1) * f && j < D.ny; j++) n += G.n[i * D.ny + j]; c[n >= THIN ? 'ok' : n >= MIN ? 'thin' : n > 0 ? 'low' : 'none']++; }
      return { sz, c, tot: nxx * nyy }; });
    const W2 = 900, H2 = 190, svg2 = svgIn(c2, W2, H2), m2 = { l: 90, r: 20 }, x2 = d3.scaleLinear().domain([0, 1]).range([m2.l, W2 - m2.r]);
    cov.forEach((d, i) => { const y = 14 + i * 36; svg2.append('text').attr('x', m2.l - 8).attr('y', y + 16).attr('text-anchor', 'end').attr('fill', COL.ink).style('font-size', '12px').text(d.sz.toFixed(1) + ' m cells'); let acc = 0;
      cats.forEach(ct => { const v = d.c[ct[0]] / d.tot; svg2.append('rect').attr('x', x2(acc)).attr('y', y).attr('width', Math.max(0, x2(acc + v) - x2(acc) - 1)).attr('height', 24).attr('fill', ct[1]).on('mousemove', ev => tip.show(d.c[ct[0]] + ' of ' + d.tot + ' cells (' + pct(v) + '): ' + ct[2] + ' smashes', ev)).on('mouseleave', tip.hide); if (v > 0.07) svg2.append('text').attr('x', x2(acc + v / 2)).attr('y', y + 16).attr('text-anchor', 'middle').attr('fill', ct[0] === 'ok' || ct[0] === 'thin' ? '#fff' : COL.ink).style('font-size', '11px').style('pointer-events', 'none').text(pct(v)); acc += v; }); });
    cats.forEach((ct, i) => { svg2.append('rect').attr('x', m2.l + i * 170).attr('y', H2 - 22).attr('width', 12).attr('height', 12).attr('fill', ct[1]); svg2.append('text').attr('x', m2.l + i * 170 + 18).attr('y', H2 - 12).attr('fill', COL.muted).style('font-size', '11px').text(ct[2] + ' smashes'); });
  }

  // ---------------------------------------------------------------- view 3: shot clusters
  function viewClusters(root) {
    const card = el(root, 'div', 'card');
    el(card, 'h2', null, 'Shot clusters: where it was hit from, where it went');
    el(card, 'p', 'note', 'Six hit zones (rear and mid-court, left / centre / right) and three landing zones make 18 clusters, defined on ShuttleSet and applied unchanged to ShuttleSet22. Arrow width = number of smashes; colour = share where ' + SUCC[S.succ] + '. Click an arrow or a row.');
    const row = el(card, 'div', 'row'); seg(row, 'Compare seasons', [['1', 'both seasons'], ['0', 'selected season only']], S.cmp ? '1' : '0', v => { S.cmp = v === '1'; draw(); });
    const flex = el(card, 'div', 'flex'), left = el(flex, 'div'), right = el(flex, 'div'); left.style.flex = '1 1 420px'; right.style.flex = '1 1 380px';
    const W = 560, H = 300, svg = svgIn(left, W, H), cm = courtMap(W, H, 22), g0 = svg.append('g'); drawCourt(g0, cm, false); const ga = svg.append('g');
    const listSvg = svgIn(right, 440, 50 + 18 * 25), info = el(root, 'div', 'card'), grp = el(root, 'div', 'card');
    function draw() {
      ga.selectAll('*').remove(); listSvg.selectAll('*').remove();
      const rows = clusterRows().map(r => ({ r, s: cstat(r), m: meta[r.cluster] })), vmax = Math.max(0.25, d3.max(rows.filter(d => status(d.s.n) !== 'hollow'), d => d.s.rate) || 0.25), nmax = d3.max(rows, d => d.s.n) || 1;
      const scale = d3.scaleLinear().domain([0, vmax]).range(['#9fc3f0', '#0f3d78']).clamp(true);
      const defs = ga.append('defs'); const mk = (id, c) => defs.append('marker').attr('id', id).attr('viewBox', '0 0 10 10').attr('refX', 7).attr('refY', 5).attr('markerWidth', 5).attr('markerHeight', 5).attr('orient', 'auto').append('path').attr('d', 'M0,0L10,5L0,10z').attr('fill', c);
      rows.sort((a, b) => (S.sel === a.r.cluster) - (S.sel === b.r.cluster)).forEach((d, i) => {
        const st = status(d.s.n), a = cm.P(d.m.hit[1], d.m.hit[0]), b = cm.P(d.m.land[1], d.m.land[0]), c = st === 'hollow' ? COL.muted : scale(d.s.rate), id = 'mk' + i, sel = S.sel === d.r.cluster; mk(id, sel ? COL.orange : c);
        ga.append('line').attr('x1', a[0]).attr('y1', a[1]).attr('x2', b[0] - 5).attr('y2', b[1]).attr('stroke', sel ? COL.orange : c).attr('stroke-width', 1 + 5 * Math.sqrt(d.s.n / nmax)).attr('stroke-dasharray', st === 'hollow' ? '4 3' : null).attr('opacity', S.sel && !sel ? 0.3 : 0.95).attr('marker-end', 'url(#' + id + ')')
          .on('mousemove', ev => tip.show('<b>' + d.r.cluster + '</b><br>' + d.m.direction + '<br>' + d.s.n + ' smashes' + (st === 'hollow' ? ' (no rate)' : ', ' + pct(d.s.rate, 1)), ev)).on('mouseleave', tip.hide).on('click', () => { S.sel = S.sel === d.r.cluster ? null : d.r.cluster; draw(); }).style('cursor', 'pointer');
      });
      D.clusters.meta.forEach(m => { /* origin and landing labels */ });
      ['rear-left', 'rear-centre', 'rear-right', 'mid-left', 'mid-centre', 'mid-right'].forEach(o => { const m = D.clusters.meta.find(x => x.origin === o), p = cm.P(m.hit[1], m.hit[0]); ga.append('circle').attr('cx', p[0]).attr('cy', p[1]).attr('r', 4).attr('fill', COL.ink); });
      ['left', 'centre', 'right'].forEach(l => { const m = D.clusters.meta.find(x => x.landing === l), p = cm.P(m.land[1], m.land[0]); ga.append('text').attr('x', p[0] + 9).attr('y', p[1] + 4).attr('fill', COL.ink).style('font-size', '11px').style('font-weight', 700).text(l); });
      // ranked list with both seasons
      const order = clusterRows('train').map(r => ({ c: r.cluster, tr: cstat(r) })), te = {}; clusterRows('test').forEach(r => { te[r.cluster] = cstat(r); });
      order.forEach(o => { o.te = te[o.c]; }); order.sort((a, b) => (S.season === 'train' ? b.tr.rate - a.tr.rate : b.te.rate - a.te.rate));
      const m = { l: 170, r: 14, t: 40 }, x = d3.scaleLinear().domain([0, Math.max(0.5, d3.max(order, o => Math.max(o.tr.hi || 0, o.te ? o.te.hi || 0 : 0)))]).range([m.l, 440 - m.r]);
      styleAxis(listSvg.append('g').attr('transform', 'translate(0,' + (m.t - 4) + ')').call(d3.axisTop(x).ticks(5).tickFormat(d3.format('.0%'))));
      order.forEach((o, i) => { const y = m.t + 12 + i * 25, sel = S.sel === o.c; const src = meta[o.c];
        if (sel) listSvg.append('rect').attr('x', 0).attr('y', y - 12).attr('width', 440).attr('height', 24).attr('fill', '#fdeee7');
        listSvg.append('text').attr('x', m.l - 8).attr('y', y + 4).attr('text-anchor', 'end').attr('fill', COL.ink).style('font-size', '11.5px').text(o.c);
        [['train', o.tr, -4], ['test', o.te, 4]].forEach(([sn, v, off]) => { if (!v || (!S.cmp && sn !== S.season)) return; const st = status(v.n); if (st === 'hollow') return; const yy = y + (S.cmp ? off : 0);
          listSvg.append('line').attr('x1', x(v.lo)).attr('x2', x(v.hi)).attr('y1', yy).attr('y2', yy).attr('stroke', SEASON_COL[sn]).attr('stroke-width', 2.2).attr('stroke-linecap', 'round').attr('opacity', sn === S.season ? 1 : 0.6);
          listSvg.append('circle').attr('cx', x(v.rate)).attr('cy', yy).attr('r', 4).attr('fill', st === 'thin' ? COL.surf : SEASON_COL[sn]).attr('stroke', SEASON_COL[sn]).attr('stroke-width', 1.8); });
        listSvg.append('rect').attr('x', 0).attr('y', y - 12).attr('width', 440).attr('height', 24).attr('fill', 'transparent').style('cursor', 'pointer').on('click', () => { S.sel = sel ? null : o.c; draw(); })
          .on('mousemove', ev => tip.show('<b>' + o.c + '</b> (' + src.direction + ')<br><span style="color:#9cc4f6">training</span>: ' + o.tr.n + ' smashes, ' + (o.tr.rate == null ? 'n/a' : pct(o.tr.rate, 1)) + '<br><span style="color:#f6b99f">test</span>: ' + (o.te ? o.te.n + ' smashes, ' + pct(o.te.rate, 1) : 'n/a'), ev)).on('mouseleave', tip.hide); });
      [['train', 'ShuttleSet'], ['test', 'ShuttleSet22']].forEach(([sn, lb], i) => { listSvg.append('circle').attr('cx', m.l + i * 100).attr('cy', 8).attr('r', 4).attr('fill', SEASON_COL[sn]); listSvg.append('text').attr('x', m.l + i * 100 + 8).attr('y', 10).attr('fill', COL.muted).style('font-size', '10.5px').text(lb); });
      // selected cluster card
      info.innerHTML = '';
      if (S.sel) { const m1 = meta[S.sel], a = cstat(clusterRows('train').find(r => r.cluster === S.sel)), b = cstat(clusterRows('test').find(r => r.cluster === S.sel));
        el(info, 'h2', null, S.sel + ' <span style="font-weight:400;color:#52514e">(' + m1.direction + ')</span>'); const t = el(info, 'table', 't');
        t.innerHTML = '<tr><th></th><th>smashes</th><th>' + SUCC[S.succ] + '</th><th>95% interval</th></tr>' + [['ShuttleSet', a], ['ShuttleSet22', b]].map(([n, v]) => '<tr><td>' + n + '</td><td>' + v.n + '</td><td>' + (status(v.n) === 'hollow' ? 'n/a (under ' + MIN + ')' : pct(v.rate, 1)) + '</td><td>' + (status(v.n) === 'hollow' ? '' : pct(v.lo, 1) + ' to ' + pct(v.hi, 1)) + '</td></tr>').join(''); }
      else { el(info, 'p', 'note', 'Select a cluster (click an arrow or a row) to compare the two seasons.'); }
      // direction groups
      grp.innerHTML = ''; el(grp, 'h2', null, 'Five direction types: a steadier summary'); el(grp, 'p', 'note', 'The ranking of single clusters moves a little between seasons, so the 18 clusters are also grouped by direction. Both seasons rank the types the same way at the bottom and top.');
      const dirs = ['to the middle', 'from the middle to the middle', 'straight', 'from the middle to a side', 'cross-court'], gsvg = svgIn(grp, 900, 40 + dirs.length * 34), mg = { l: 230, r: 30 };
      const gstat = (season, dir) => { let n = 0, k = 0; clusterRows(season).forEach(r => { if (meta[r.cluster].direction === dir) { const c = cstat(r); n += c.n; k += c.k; } }); const ci = wilson(k, n); return { n, k, rate: n ? k / n : 0, lo: ci[0], hi: ci[1] }; };
      const all = dirs.flatMap(d => ['train', 'test'].map(s => gstat(s, d))), xg = d3.scaleLinear().domain([0, Math.max(0.4, d3.max(all, v => v.hi))]).range([mg.l, 900 - mg.r]);
      styleAxis(gsvg.append('g').attr('transform', 'translate(0,' + (36 + dirs.length * 34 - 14) + ')').call(d3.axisBottom(xg).ticks(6).tickFormat(d3.format('.0%'))));
      dirs.forEach((dname, i) => { const y = 22 + i * 34; gsvg.append('text').attr('x', mg.l - 8).attr('y', y + 4).attr('text-anchor', 'end').attr('fill', COL.ink).style('font-size', '12px').text(dname);
        ['train', 'test'].forEach((sn, j) => { const v = gstat(sn, dname), yy = y + (j ? 7 : -7); gsvg.append('line').attr('x1', xg(v.lo)).attr('x2', xg(v.hi)).attr('y1', yy).attr('y2', yy).attr('stroke', SEASON_COL[sn]).attr('stroke-width', 2.4).attr('stroke-linecap', 'round'); gsvg.append('circle').attr('cx', xg(v.rate)).attr('cy', yy).attr('r', 5).attr('fill', SEASON_COL[sn])
          .on('mousemove', ev => tip.show('<b>' + dname + '</b> (' + SEASONS[sn] + ')<br>' + v.n + ' smashes, ' + pct(v.rate, 1) + ' (' + pct(v.lo, 1) + ' to ' + pct(v.hi, 1) + ')', ev)).on('mouseleave', tip.hide); }); });
    }
    draw();
  }

  // ---------------------------------------------------------------- view 4: reach
  function viewReach(root) {
    const card = el(root, 'div', 'card');
    el(card, 'h2', null, 'Reach view: one smash, and how far off the line the opponent was');
    el(card, 'p', 'note', 'The dashed line is the flight of the smash (hit point to the recorded landing point). The dotted segment is d, the opponent’s shortest distance to that line. The model’s probability is for the smash being won directly. For a returned smash the recorded landing point is where the opponent met the shuttle.');
    const row = el(card, 'div', 'row'); let list = [];
    seg(row, 'Show', [['all', 'all'], ['1', 'won directly'], ['0', 'returned']], S.exOut, v => { S.exOut = v; refilter(); });
    const sl = range(row, 'Smash', 1, 10, 1, 1, v => '#' + v + ' of ' + list.length, v => { S.exIdx = v - 1; draw(); });
    const bp = el(row, 'button', 'btn', '◀ previous'); bp.onclick = () => step(-1); const bn = el(row, 'button', 'btn', 'next ▶'); bn.onclick = () => step(1);
    const W = 900, H = 350, svg = svgIn(card, W, H), cm = courtMap(W, H, 34); drawCourt(svg.append('g'), cm); const gd = svg.append('g'), read = el(card, 'div', 'row');
    const cur = el(root, 'div', 'card'); el(cur, 'h2', null, 'Win rate by reach (d)'); el(cur, 'p', 'note', 'The orange line marks the d of the smash above. Hollow dots have fewer than ' + MIN + ' smashes.'); const csvg = svgIn(cur, 900, 280);
    function refilter() { list = D.examples.filter(e => e.season === S.season && (S.kind === 'all' || e.kind === S.kind) && (S.exOut === 'all' || String(e.win) === S.exOut)); S.exIdx = 0; sl.max = Math.max(1, list.length); sl.setv(1); draw(); }
    function step(k) { if (!list.length) return; S.exIdx = (S.exIdx + k + list.length) % list.length; sl.setv(S.exIdx + 1); draw(); }
    function draw() {
      gd.selectAll('*').remove(); read.innerHTML = ''; sl.parentNode.querySelector('.v').textContent = '#' + (S.exIdx + 1) + ' of ' + list.length;
      if (!list.length) { read.innerHTML = '<div class="warn">No example matches these settings.</div>'; drawCurve(null); return; }
      const e = list[Math.min(S.exIdx, list.length - 1)], col = e.win ? COL.orange : COL.blue, sP = cm.P(e.sx, e.sy), hP = cm.P(e.hx, e.hy), lP = cm.P(e.lx, e.ly), oP = cm.P(e.ox, e.oy);
      const dx = lP[0] - hP[0], dy = lP[1] - hP[1], t = ((oP[0] - hP[0]) * dx + (oP[1] - hP[1]) * dy) / (dx * dx + dy * dy || 1), F = [hP[0] + t * dx, hP[1] + t * dy];
      gd.append('line').attr('x1', hP[0] - dx * 0.25).attr('y1', hP[1] - dy * 0.25).attr('x2', lP[0] + dx * 0.25).attr('y2', lP[1] + dy * 0.25).attr('stroke', col).attr('opacity', 0.35);
      gd.append('line').attr('x1', hP[0]).attr('y1', hP[1]).attr('x2', lP[0]).attr('y2', lP[1]).attr('stroke', col).attr('stroke-width', 3.2).attr('stroke-dasharray', '8 5');
      gd.append('line').attr('x1', oP[0]).attr('y1', oP[1]).attr('x2', F[0]).attr('y2', F[1]).attr('stroke', COL.ink).attr('stroke-width', 2).attr('stroke-dasharray', '2 3');
      gd.append('text').attr('x', (oP[0] + F[0]) / 2 + 8).attr('y', (oP[1] + F[1]) / 2 + 4).attr('fill', COL.ink).style('font-weight', 700).style('font-size', '13px').text('d = ' + e.d.toFixed(2) + ' m');
      gd.append('path').attr('d', d3.symbol(d3.symbolTriangle, 150)()).attr('transform', 'translate(' + sP[0] + ',' + sP[1] + ')').attr('fill', COL.ink).attr('stroke', '#fff'); gd.append('text').attr('x', sP[0]).attr('y', sP[1] - 12).attr('text-anchor', 'middle').attr('fill', COL.ink).style('font-size', '11px').text('shooter');
      gd.append('circle').attr('cx', hP[0]).attr('cy', hP[1]).attr('r', 8).attr('fill', 'none').attr('stroke', COL.ink).attr('stroke-width', 2.2); gd.append('text').attr('x', hP[0]).attr('y', hP[1] + 22).attr('text-anchor', 'middle').attr('fill', COL.ink).style('font-size', '11px').text('hit point');
      gd.append('path').attr('d', d3.symbol(d3.symbolCross, 150)()).attr('transform', 'translate(' + lP[0] + ',' + lP[1] + ') rotate(45)').attr('fill', col).attr('stroke', '#fff'); gd.append('text').attr('x', lP[0] + 12).attr('y', lP[1] - 8).attr('fill', col).style('font-size', '11px').style('font-weight', 700).text(e.win ? 'landing' : 'contact point');
      gd.append('circle').attr('cx', oP[0]).attr('cy', oP[1]).attr('r', 10).attr('fill', col).attr('stroke', '#fff').attr('stroke-width', 2.2); gd.append('text').attr('x', oP[0]).attr('y', oP[1] + 4).attr('text-anchor', 'middle').attr('fill', '#fff').style('font-size', '11px').style('font-weight', 700).text('O'); gd.append('text').attr('x', oP[0]).attr('y', oP[1] + 24).attr('text-anchor', 'middle').attr('fill', COL.ink).style('font-size', '11px').text('opponent');
      const kv = el(read, 'dl', 'kv'); kv.style.flex = '1 1 280px';
      [['Result', '<b style="color:' + col + '">' + (e.win ? 'won directly' : 'returned') + '</b>' + (e.s1 == null ? '' : '; the shooter ' + (e.s1 ? 'won' : 'lost') + ' the rally')], ['Kind / cluster', (e.kind === 'wrist' ? 'wrist smash' : 'smash') + (e.cluster ? ' · ' + e.cluster : '')],
        ['Reach d', e.d.toFixed(2) + ' m from the line of flight'], ['Distance from hit point', e.run.toFixed(1) + ' m; ' + e.home.toFixed(1) + ' m from the centre of their half'],
        ['Model: won directly', '<b>' + pct(e.p, 0) + '</b> ' + (S.season === 'train' ? '(out of fold)' : '(frozen model)')]].forEach(([a, b]) => { el(kv, 'dt', null, a); el(kv, 'dd', null, b); });
      const bar = el(read, 'div'); bar.style.flex = '1 1 200px'; bar.innerHTML = '<div style="font-size:12px;color:#52514e;margin-bottom:3px">model probability of a direct win</div><div style="height:12px;background:#eceae4;border-radius:6px"><div style="height:12px;width:' + Math.round(100 * Math.min(1, e.p)) + '%;background:' + COL.blue + ';border-radius:6px"></div></div>';
      drawCurve(e);
    }
    function drawCurve(e) {
      csvg.selectAll('*').remove(); const W2 = 900, H2 = 280, m = { l: 56, r: 20, t: 14, b: 44 }, dc = D.dcurve[S.season][S.kind][S.succ], ed = D.dEdges, pts = dc.n.map((n, i) => { const ci = wilson(dc.k[i], n); return { i, n, k: dc.k[i], rate: n ? dc.k[i] / n : 0, lo: ci[0], hi: ci[1], x: i < ed.length - 2 ? (ed[i] + ed[i + 1]) / 2 : ed[i] + 0.25, st: status(n) }; });
      const ok = pts.filter(p => p.st !== 'hollow'), x = d3.scaleLinear().domain([0, 4]).range([m.l, W2 - m.r]), y = d3.scaleLinear().domain([0, Math.max(0.3, d3.max(ok, p => p.hi) || 0.3)]).range([H2 - m.b, m.t]);
      axes(csvg, x, y, { W: W2, H: H2, m, xl: 'd: opponent’s distance from the line of flight (m)', yl: 'share where ' + SUCC[S.succ], yfmt: d3.format('.0%') });
      csvg.append('path').datum(ok).attr('fill', 'none').attr('stroke', COL.blue).attr('stroke-width', 1.8).attr('opacity', 0.6).attr('d', d3.line().x(p => x(p.x)).y(p => y(p.rate)));
      pts.forEach(p => { if (p.st !== 'hollow') csvg.append('line').attr('x1', x(p.x)).attr('x2', x(p.x)).attr('y1', y(p.lo)).attr('y2', y(p.hi)).attr('stroke', COL.blue).attr('stroke-width', 2);
        csvg.append('circle').attr('cx', x(p.x)).attr('cy', p.st === 'hollow' ? y(0) : y(p.rate)).attr('r', 3 + Math.sqrt(p.n) / 6).attr('fill', p.st === 'hollow' ? COL.surf : COL.blue).attr('stroke', p.st === 'hollow' ? COL.muted : COL.blue).attr('stroke-width', 1.8)
          .on('mousemove', ev => tip.show('<b>d ' + ed[p.i] + (p.i < ed.length - 2 ? '–' + ed[p.i + 1] : '+') + ' m</b><br>' + p.n + ' smashes' + (p.st === 'hollow' ? ' (no rate)' : '<br>' + p.k + ' = ' + pct(p.rate, 1) + ' (' + pct(p.lo) + ' to ' + pct(p.hi) + ')'), ev)).on('mouseleave', tip.hide); });
      if (e) csvg.append('line').attr('x1', x(Math.min(4, e.d))).attr('x2', x(Math.min(4, e.d))).attr('y1', m.t).attr('y2', H2 - m.b).attr('stroke', COL.orange).attr('stroke-width', 2).attr('stroke-dasharray', '5 3');
    }
    refilter();
  }

  // ---------------------------------------------------------------- view 5: calibration
  function viewCalibration(root) {
    const card = el(root, 'div', 'card');
    el(card, 'h2', null, 'Calibration view: where the model’s probabilities can be trusted');
    if (S.succ === 'S1') { el(card, 'div', 'warn', 'The probability model is for “won the point directly”. Switch the success definition to that one to see its calibration.'); const b = el(card, 'button', 'btn', 'Switch to “won the point directly”'); b.style.marginTop = '8px'; b.onclick = () => { S.succ = 'S2'; SS.render(); }; return; }
    el(card, 'p', 'note', 'Smashes are grouped by the probability the model gave them; the dots show how often they really were won directly. On the diagonal the model is right. ' + (S.season === 'train' ? 'ShuttleSet predictions are out of fold (the model never saw the match).' : 'These are the frozen model’s predictions on the held-out season.'));
    const row = el(card, 'div', 'row'); seg(row, 'Other season', [['1', 'show'], ['0', 'hide']], S.cmp ? '1' : '0', v => { S.cmp = v === '1'; draw(); });
    const flex = el(root, 'div', 'flex'), c1 = el(flex, 'div', 'card'), c2 = el(flex, 'div', 'card'); c1.style.flex = '1 1 380px'; c2.style.flex = '1 1 420px';
    el(c1, 'h2', null, 'Reliability'); const rs = svgIn(c1, 460, 360); el(c2, 'h2', null, 'By shot cluster'); const cs = svgIn(c2, 520, 80 + 18 * 25); const sum = el(root, 'div', 'card');
    function draw() {
      rs.selectAll('*').remove(); cs.selectAll('*').remove(); sum.innerHTML = '';
      const W = 460, H = 360, m = { l: 52, r: 16, t: 14, b: 44 }, x = d3.scaleLinear().domain([0, 0.7]).range([m.l, W - m.r]), y = d3.scaleLinear().domain([0, 0.7]).range([H - m.b, m.t]);
      axes(rs, x, y, { W, H, m, xl: 'probability given by the model', yl: 'share really won directly', xfmt: d3.format('.0%'), yfmt: d3.format('.0%') });
      rs.append('line').attr('x1', x(0)).attr('y1', y(0)).attr('x2', x(0.7)).attr('y2', y(0.7)).attr('stroke', COL.ink);
      ['train', 'test'].forEach(sn => { if (sn !== S.season && !S.cmp) return; const pts = D.reliab[sn].map(([p, k, n]) => { const ci = wilson(k, n); return { p, k, n, rate: k / n, lo: ci[0], hi: ci[1] }; }), c = SEASON_COL[sn], faint = sn !== S.season;
        rs.append('path').datum(pts).attr('fill', 'none').attr('stroke', c).attr('stroke-width', 2).attr('opacity', faint ? 0.5 : 1).attr('stroke-dasharray', faint ? '5 4' : null).attr('d', d3.line().x(p => x(p.p)).y(p => y(p.rate)));
        pts.forEach(p => { rs.append('line').attr('x1', x(p.p)).attr('x2', x(p.p)).attr('y1', y(Math.min(0.7, p.lo))).attr('y2', y(Math.min(0.7, p.hi))).attr('stroke', c).attr('opacity', faint ? 0.4 : 0.8);
          rs.append('circle').attr('cx', x(p.p)).attr('cy', y(Math.min(0.7, p.rate))).attr('r', 4.5).attr('fill', faint ? COL.surf : c).attr('stroke', c).attr('stroke-width', 2).on('mousemove', ev => tip.show('<b>' + SEASONS[sn] + '</b><br>model said ' + pct(p.p, 1) + '; really ' + pct(p.rate, 1) + ' (' + pct(p.lo) + ' to ' + pct(p.hi) + ')<br>' + p.n + ' smashes', ev)).on('mouseleave', tip.hide); }); });
      // by cluster: predicted vs observed on the rows that have a prediction
      const rows = clusterRows().filter(r => r.p_n >= MIN).map(r => { const ci = wilson(r.p_wins, r.p_n); return { c: r.cluster, n: r.p_n, obs: r.p_wins / r.p_n, lo: ci[0], hi: ci[1], pred: r.p_mean, st: status(r.p_n) }; }).sort((a, b) => b.pred - a.pred);
      const W2 = 520, m2 = { l: 170, r: 16, t: 22 }, x2 = d3.scaleLinear().domain([0, Math.max(0.5, d3.max(rows, r => Math.max(r.hi, r.pred)))]).range([m2.l, W2 - m2.r]);
      styleAxis(cs.append('g').attr('transform', 'translate(0,' + (m2.t - 6) + ')').call(d3.axisTop(x2).ticks(5).tickFormat(d3.format('.0%'))));
      let off = 0;
      rows.forEach((r, i) => { const yy = m2.t + 12 + i * 25, inside = r.pred >= r.lo && r.pred <= r.hi, bad = !inside; if (bad) off++;
        if (bad) cs.append('rect').attr('x', 0).attr('y', yy - 12).attr('width', W2).attr('height', 24).attr('fill', '#fdeee7');
        cs.append('text').attr('x', m2.l - 8).attr('y', yy + 4).attr('text-anchor', 'end').attr('fill', COL.ink).style('font-size', '11.5px').text(r.c);
        cs.append('line').attr('x1', x2(r.lo)).attr('x2', x2(r.hi)).attr('y1', yy).attr('y2', yy).attr('stroke', COL.orange).attr('stroke-width', 2.4).attr('stroke-linecap', 'round');
        cs.append('circle').attr('cx', x2(r.obs)).attr('cy', yy).attr('r', 4.5).attr('fill', r.st === 'thin' ? COL.surf : COL.orange).attr('stroke', COL.orange).attr('stroke-width', 2);
        cs.append('path').attr('d', d3.symbol(d3.symbolDiamond, 90)()).attr('transform', 'translate(' + x2(r.pred) + ',' + yy + ')').attr('fill', COL.blue).attr('stroke', '#fff');
        cs.append('rect').attr('x', 0).attr('y', yy - 12).attr('width', W2).attr('height', 24).attr('fill', 'transparent').on('mousemove', ev => tip.show('<b>' + r.c + '</b> (' + r.n + ' smashes)<br>model average ' + pct(r.pred, 1) + '<br>really ' + pct(r.obs, 1) + ' (' + pct(r.lo, 1) + ' to ' + pct(r.hi, 1) + ')<br>' + (inside ? 'the model’s average is inside the interval' : r.pred > r.obs ? '<b>model over-predicts here</b>' : '<b>model under-predicts here</b>') + (r.st === 'thin' ? '<br>thin evidence' : ''), ev)).on('mouseleave', tip.hide); });
      cs.append('path').attr('d', d3.symbol(d3.symbolDiamond, 90)()).attr('transform', 'translate(' + (m2.l + 6) + ',' + (m2.t + 12 + rows.length * 25 + 2) + ')').attr('fill', COL.blue);
      cs.append('text').attr('x', m2.l + 16).attr('y', m2.t + 12 + rows.length * 25 + 6).attr('fill', COL.muted).style('font-size', '11px').text('model average');
      cs.append('circle').attr('cx', m2.l + 130).attr('cy', m2.t + 12 + rows.length * 25 + 2).attr('r', 4.5).attr('fill', COL.orange); cs.append('text').attr('x', m2.l + 140).attr('y', m2.t + 12 + rows.length * 25 + 6).attr('fill', COL.muted).style('font-size', '11px').text('really won directly (95% interval)');
      const f = D.facts[S.season];
      el(sum, 'h2', null, 'What this says'); el(sum, 'p', 'note', 'Shaded rows: the model’s average falls outside the interval of what really happened. ' + off + ' of ' + rows.length + ' clusters are shaded for ' + SEASONS[S.season] + '. Calibration slope ' + f.slope.toFixed(2) + ' (1 is perfect; below 1 means the probabilities are too extreme), calibration error ' + f.ece.toFixed(3) + '. ' + (S.season === 'test' ? 'On the test season the model over-predicts because fewer smashes were won directly (' + pct(f.rate, 1) + ' against ' + pct(D.facts.train.rate, 1) + '); it was not recalibrated on the test set.' : ''));
    }
    draw();
  }

  // ---------------------------------------------------------------- view 6: about
  function viewAbout(root) {
    const f = D.facts, card = el(root, 'div', 'card');
    el(card, 'h2', null, 'About this tool'); el(card, 'p', 'note', 'A retrospective analysis of badminton smashes: it explains what happened given where the smash went, and does not predict a smash before it is hit.');
    const t = el(card, 'table', 't');
    t.innerHTML = '<tr><th></th><th>ShuttleSet (training)</th><th>ShuttleSet22 (held-out test)</th></tr>' +
      '<tr><td>Matches</td><td>' + f.matches.train + '</td><td>' + f.matches.test + '</td></tr><tr><td>Smashes used by the model</td><td>' + f.train.n.toLocaleString() + '</td><td>' + f.test.n.toLocaleString() + '</td></tr>' +
      '<tr><td>Won directly</td><td>' + pct(f.train.rate, 1) + '</td><td>' + pct(f.test.rate, 1) + '</td></tr><tr><td>Model AUC</td><td>' + f.train.auc.toFixed(3) + ' (cross-validation)</td><td>' + f.test.auc.toFixed(3) + ' (' + f.test_auc_ci[0].toFixed(3) + ' to ' + f.test_auc_ci[1].toFixed(3) + ')</td></tr>' +
      '<tr><td>Model log loss</td><td>' + f.train.ll.toFixed(3) + '</td><td>' + f.test.ll.toFixed(3) + ' (' + f.test_ll_ci[0].toFixed(3) + ' to ' + f.test_ll_ci[1].toFixed(3) + ')</td></tr><tr><td>Calibration slope</td><td>' + f.train.slope.toFixed(2) + '</td><td>' + f.test.slope.toFixed(2) + '</td></tr>';
    const c2 = el(root, 'div', 'card'); el(c2, 'h2', null, 'How to read it');
    const ul = el(c2, 'ul'); ['<b>Success definitions.</b> “Won the point directly” (S2): the smash was not returned and the shooter won the rally with it; shooter errors are left out. “The shooter won the rally” (S1): the shooter won the rally, whatever happened after.',
      '<b>Season.</b> ShuttleSet is the training data (44 matches). ShuttleSet22 (48 matches here) is the held-out later season, scored once with the frozen model.',
      '<b>Minimum count.</b> A rate is shown only with at least ' + MIN + ' smashes behind it; ' + MIN + ' to ' + (THIN - 1) + ' is marked thin evidence; fewer shows a hollow shape and the count. Every rate has a 95% interval.',
      '<b>The model.</b> Gradient boosting on hit-time features plus the flight direction and d, one model per smash kind. ShuttleSet predictions are out of fold. It is over-confident on the test season.',
      '<b>Landing point.</b> For a returned smash the recorded landing point is where the opponent met the shuttle, so landing-based groupings partly reflect the outcome.',
      '<b>Flagged strokes.</b> ' + f.flagged + ' test strokes from rallies with bad court geometry are left out of every view that uses positions.',
      '<b>Evidence, not advice.</b> Differences between clusters are descriptive; the ranking of individual clusters moves a little between seasons.'].forEach(h => el(ul, 'li', null, h));
  }

  SS.clusterMap = viewClusters;
  SS.register('court', 'Court', viewCourt, ['succ', 'season', 'kind']);
  SS.register('evidence', 'Evidence', viewEvidence, ['succ', 'season', 'kind']);
  SS.register('reach', 'Reach', viewReach, ['succ', 'season', 'kind']);
  SS.register('calibration', 'Calibration', viewCalibration, ['succ', 'season']);
  SS.register('about', 'About', viewAbout, []);
})();
