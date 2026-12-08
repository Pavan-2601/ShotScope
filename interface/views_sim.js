/* ShotScope: the smash simulator.
   One smash is animated on the court: the shuttle flies from the hit point to the landing point while the opponent runs towards the flight line.
   Three things are shown side by side: (1) a simple reach check (can the opponent get there in time?), whose speeds are assumptions you can change,
   (2) the frozen model's probability for a smash like this one, and (3) what really happened to smashes of the same cluster.
   The reach check is an illustration, not a fitted model. */
(function () {
  'use strict';
  const { D, COL, S, el, seg, range, svgIn, styleAxis, axes, courtMap, drawCourt, opponentLinesOnTop, pct, wilson, status, tip, meta, MIN } = SS;
  const SM = D.sim, KINDS = ['smash', 'wrist smash'];
  const st = { kind: 0, oi: 1, L: [4.6, 10.7], O: [2.3, 10.4], vo: SM.reach_check.vo, reach: SM.reach_check.reach, vs: SM.speed['0'].shuttle_median, mode: 'land', t: 0, playing: false, scale: 0.25, ex: null, exFilter: 'any', raf: 0, last: 0 };
  const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  const zoneOf = x => (x < 2.03 ? 'left' : x < 4.07 ? 'centre' : 'right');

  function hitPoint() { return st.ex ? [st.ex.hx, st.ex.hy] : [SM.origins[st.oi].hx, SM.origins[st.oi].hy]; }
  function shooterPoint() { return st.ex ? [st.ex.sx, st.ex.sy] : [SM.origins[st.oi].sx, SM.origins[st.oi].sy]; }

  function solve() {
    const H = hitPoint(), L = st.L, O = st.O, Ld = dist(H, L), T = Ld / st.vs, dy = L[1] - H[1];
    const uNet = Math.max(0, Math.min(1, (6.7 - H[1]) / (dy || 1e-9))), N = 240, s = [];
    for (let i = 0; i <= N; i++) { const u = uNet + (1 - uNet) * i / N, P = [H[0] + u * (L[0] - H[0]), H[1] + u * (L[1] - H[1])], ts = u * T, dd = dist(O, P), need = Math.max(0, dd - st.reach) / st.vo; s.push({ u, P, ts, dd, need, slack: ts - need }); }
    const ok = s.find(q => q.slack >= 0), best = s.reduce((a, b) => (b.slack > a.slack ? b : a));
    const tgt = ok || best, away = Math.max(0, tgt.dd - st.reach), dir = tgt.dd ? [(tgt.P[0] - O[0]) / tgt.dd, (tgt.P[1] - O[1]) / tgt.dd] : [0, 0];
    const dline = Math.abs((L[0] - H[0]) * (H[1] - O[1]) - (H[0] - O[0]) * (L[1] - H[1])) / (Ld || 1);
    return { H, L, O, Ld, T, uNet, s, ok, best, tgt, away, dir, returned: !!ok, tEnd: (ok ? ok.ts : T), dline, slack: best.slack, shortM: Math.max(0, -best.slack * st.vo) };
  }
  function modelP(sol) {
    const g = (x, a) => a.reduce((bi, v, i) => (Math.abs(v - x) < Math.abs(a[bi] - x) ? i : bi), 0);
    const xi = g(sol.L[0], SM.lx), yi = g(sol.L[1], SM.ly), ix = Math.max(0, Math.min(SM.gx.length - 1, Math.round((sol.O[0] - SM.gx[0]) / 0.5))), iy = Math.max(0, Math.min(SM.gy.length - 1, Math.round((sol.O[1] - SM.gy[0]) / 0.5)));
    const arr = SM.prob[st.kind + '|' + st.oi + '|' + xi + '|' + yi]; return arr ? arr[ix * SM.gy.length + iy] / 1000 : null;
  }
  const clusterName = () => SM.origins[st.oi].zone + ' to ' + zoneOf(st.L[0]);

  function viewSim(root) {
    const top = el(root, 'div', 'card');
    el(top, 'h2', null, 'Smash simulator: watch one smash, and see how the opponent’s reach decides it');
    el(top, 'p', 'note', 'Choose where the smash is hit from, click the opponent’s half to place the landing point or the opponent, then press Play (or drag the time slider). The opponent runs towards the flight line at the speed you set; if there is a point on the line they can reach before the shuttle gets there, the smash is returned. The reach check is an illustration with assumptions you control; the model and the data below it are real.');
    const r1 = el(top, 'div', 'row'), r2 = el(top, 'div', 'row'), r3 = el(top, 'div', 'row');
    seg(r1, 'Smash', [['0', 'smash'], ['1', 'wrist smash']], String(st.kind), v => { st.kind = +v; st.vs = SM.speed[v].shuttle_median; vsR.setv(st.vs); st.ex = null; reset(); });
    seg(r1, 'Hit from', SM.origins.map((o, i) => [String(i), o.zone]), String(st.oi), v => { st.oi = +v; st.ex = null; reset(); });
    seg(r1, 'Click places', [['land', 'landing point'], ['opp', 'opponent']], st.mode, v => { st.mode = v; });
    const voR = range(r2, 'Opponent speed', 2, 8, 0.1, st.vo, v => v.toFixed(1) + ' m/s', v => { st.vo = v; reset(true); });
    const rcR = range(r2, 'Reach', 0, 1.5, 0.1, st.reach, v => v.toFixed(1) + ' m', v => { st.reach = v; reset(true); });
    const vsR = range(r2, 'Shuttle speed', 14, 32, 0.5, st.vs, v => v.toFixed(1) + ' m/s', v => { st.vs = v; reset(true); });
    const rc = SM.reach_check;
    el(top, 'p', 'note', 'Defaults: ' + rc.vo + ' m/s and ' + rc.reach + ' m reach, the pair that best separates won from returned smashes on ShuttleSet (AUC ' + rc.train.auc.toFixed(2) + ', balanced accuracy ' + pct(rc.train.balanced_accuracy) + '); unchanged, it scores AUC ' + rc.test.auc.toFixed(2) + ' and balanced accuracy ' + pct(rc.test.balanced_accuracy) + ' on ShuttleSet22 (the full model: AUC ' + SS.D.results.models.find(m => m.key === 'M1').auc.toFixed(2) + '). Measured on ShuttleSet, opponents averaged ' + SM.opp_speed.median + ' m/s (75th percentile ' + SM.opp_speed.p75 + ', 90th ' + SM.opp_speed.p90 + ') from where they stood at the smash to where they met it, over the flight time. Shuttle speed: median ' + SM.speed['0'].shuttle_median + ' m/s for a smash, ' + SM.speed['1'].shuttle_median + ' for a wrist smash.').style.margin = '2px 0 4px';
    const tR = range(r3, 'Time', 0, 1, 0.005, 0, v => v.toFixed(2) + ' s', v => { st.t = v; draw(); });
    const bPlay = el(r3, 'button', 'btn', '▶ Play'), bReset = el(r3, 'button', 'btn', '↺ Reset');
    range(r3, 'Slow motion', 0.05, 1, 0.05, st.scale, v => (v === 1 ? 'real time' : '×' + v.toFixed(2)), v => { st.scale = v; });
    seg(r3, 'Real smash', [['any', 'any'], ['1', 'won directly'], ['0', 'returned']], st.exFilter, v => { st.exFilter = v; });
    const bEx = el(r3, 'button', 'btn', 'Replay a real smash from ShuttleSet22'); bEx.onclick = loadExample;

    const card = el(root, 'div', 'card'), W = 900, H = 440, svg = svgIn(card, W, H), cm = courtMap(W, H, 34);
    drawCourt(svg.append('g'), cm);
    const gl = svg.append('g'), gx = svg.append('g'), gd = svg.append('g'), hit = svg.append('rect').attr('x', cm.X(6.7)).attr('y', cm.Y(0)).attr('width', 6.7 * cm.s).attr('height', 6.1 * cm.s).attr('fill', 'transparent').style('cursor', 'crosshair');
    const banner = el(card, 'div', 'row'), lower = el(root, 'div', 'flex'), c1 = el(lower, 'div', 'card'), c2 = el(lower, 'div', 'card');
    el(c1, 'h2', null, 'Can the opponent get there in time?'); el(c1, 'p', 'note', 'Along the flight line: the shuttle’s clock (blue) against the time the opponent needs to reach each point (orange). Where orange is below blue the point can be reached (green). The shuttle can only be hit after it crosses the net.');
    const tsvg = svgIn(c1, 480, 290), info = el(c2, 'div'); c1.style.flex = '1 1 440px'; c2.style.flex = '1 1 380px';

    hit.on('click', ev => { const r = svg.node().getBoundingClientRect(), sc = W / r.width, [x, y] = cm.inv((ev.clientX - r.left) * sc, (ev.clientY - r.top) * sc); if (y < 6.8 || y > 13.4 || x < 0.1 || x > 6.0) return;
      if (st.mode === 'land') st.L = [x, y]; else st.O = [x, y]; if (st.ex) st.ex = Object.assign({}, st.ex, { modified: true }); reset(); });
    hit.on('mousemove', ev => tip.show(st.mode === 'land' ? 'click to place the landing point' : 'click to place the opponent', ev)).on('mouseleave', tip.hide);

    function reset(keepTime) { stop(); const sol = solve(); tR.max = (sol.tEnd + 0.4).toFixed(2); if (!keepTime) { st.t = 0; tR.setv(0); } else { st.t = Math.min(st.t, sol.tEnd + 0.4); tR.setv(st.t); } draw(); }
    function stop() { st.playing = false; cancelAnimationFrame(st.raf); bPlay.textContent = '▶ Play'; }
    bReset.onclick = () => { st.t = 0; reset(); };
    bPlay.onclick = () => { if (st.playing) { stop(); return; } const sol = solve(); if (st.t >= sol.tEnd + 0.39) { st.t = 0; } st.playing = true; bPlay.textContent = '❚❚ Pause'; st.last = performance.now(); st.raf = requestAnimationFrame(tick); };
    function tick(now) { if (!st.playing) return; const sol = solve(), dt = (now - st.last) / 1000 * st.scale; st.last = now; st.t = Math.min(sol.tEnd + 0.4, st.t + dt); tR.setv(st.t); draw(); if (st.t >= sol.tEnd + 0.4 - 1e-6) { stop(); return; } st.raf = requestAnimationFrame(tick); }
    function loadExample() { const pool = D.examples.filter(e => e.season === 'test' && (st.exFilter === 'any' || String(e.win) === st.exFilter)); if (!pool.length) return; const e = pool[Math.floor(Math.random() * pool.length)];
      st.ex = e; st.kind = e.kind === 'wrist' ? 1 : 0; st.L = [e.lx, e.ly]; st.O = [e.ox, e.oy]; st.vs = SM.speed[st.kind].shuttle_median; vsR.setv(st.vs); st.oi = SM.origins.reduce((bi, o, i) => (Math.hypot(o.hx - e.hx, o.hy - e.hy) < Math.hypot(SM.origins[bi].hx - e.hx, SM.origins[bi].hy - e.hy) ? i : bi), 0); reset(); }

    function draw() {
      const sol = solve(), P = cm.P, t = st.t; gl.selectAll('*').remove(); gx.selectAll('*').remove(); gd.selectAll('*').remove();
      const Hp = P(sol.H[0], sol.H[1]), Lp = P(sol.L[0], sol.L[1]), Op = P(sol.O[0], sol.O[1]), Sp = P(...shooterPoint());
      // plan: flight line, reachable stretch, opponent's route
      gl.append('line').attr('x1', Hp[0]).attr('y1', Hp[1]).attr('x2', Lp[0]).attr('y2', Lp[1]).attr('stroke', COL.ink).attr('stroke-width', 1.6).attr('stroke-dasharray', '7 5').attr('opacity', 0.55);
      const feas = sol.s.filter(q => q.slack >= 0); if (feas.length) { const a = P(feas[0].P[0], feas[0].P[1]), b = P(feas[feas.length - 1].P[0], feas[feas.length - 1].P[1]); gl.append('line').attr('x1', a[0]).attr('y1', a[1]).attr('x2', b[0]).attr('y2', b[1]).attr('stroke', COL.aqua).attr('stroke-width', 7).attr('opacity', 0.5).attr('stroke-linecap', 'round'); }
      const tg = P(sol.tgt.P[0], sol.tgt.P[1]); gl.append('line').attr('x1', Op[0]).attr('y1', Op[1]).attr('x2', tg[0]).attr('y2', tg[1]).attr('stroke', COL.orange).attr('stroke-width', 1.4).attr('stroke-dasharray', '2 4');
      gl.append('circle').attr('cx', Op[0]).attr('cy', Op[1]).attr('r', 9).attr('fill', 'none').attr('stroke', COL.orange).attr('stroke-dasharray', '3 3').attr('opacity', 0.7);
      gl.append('path').attr('d', d3.symbol(d3.symbolTriangle, 150)()).attr('transform', 'translate(' + Sp[0] + ',' + Sp[1] + ')').attr('fill', COL.ink).attr('stroke', '#fff');
      gl.append('text').attr('x', Sp[0]).attr('y', Sp[1] - 12).attr('text-anchor', 'middle').attr('fill', COL.ink).style('font-size', '11px').text('shooter');
      gl.append('circle').attr('cx', Hp[0]).attr('cy', Hp[1]).attr('r', 7).attr('fill', 'none').attr('stroke', COL.ink).attr('stroke-width', 2);
      gl.append('path').attr('d', d3.symbol(d3.symbolCross, 130)()).attr('transform', 'translate(' + Lp[0] + ',' + Lp[1] + ') rotate(45)').attr('fill', COL.ink).attr('stroke', '#fff');
      gl.append('text').attr('x', Lp[0] + 10).attr('y', Lp[1] - 8).attr('fill', COL.ink).style('font-size', '11px').text('landing point');
      // state at time t
      const u = Math.min(1, Math.min(t, sol.tEnd) * st.vs / sol.Ld), Sh = P(sol.H[0] + u * (sol.L[0] - sol.H[0]), sol.H[1] + u * (sol.L[1] - sol.H[1]));
      const step = Math.min(st.vo * t, sol.away), Opos = P(sol.O[0] + sol.dir[0] * step, sol.O[1] + sol.dir[1] * step);
      const trail = d3.range(0, u, 0.04).map(q => P(sol.H[0] + q * (sol.L[0] - sol.H[0]), sol.H[1] + q * (sol.L[1] - sol.H[1]))); trail.forEach(q => gd.append('circle').attr('cx', q[0]).attr('cy', q[1]).attr('r', 2.2).attr('fill', COL.blue).attr('opacity', 0.55));
      gd.append('circle').attr('cx', Opos[0]).attr('cy', Opos[1]).attr('r', st.reach * cm.s).attr('fill', COL.orange).attr('fill-opacity', 0.1).attr('stroke', COL.orange).attr('stroke-width', 1.2);
      gd.append('circle').attr('cx', Opos[0]).attr('cy', Opos[1]).attr('r', 9).attr('fill', COL.orange).attr('stroke', '#fff').attr('stroke-width', 2); gd.append('text').attr('x', Opos[0]).attr('y', Opos[1] + 4).attr('text-anchor', 'middle').attr('fill', '#fff').style('font-size', '11px').style('font-weight', 700).text('O');
      gd.append('circle').attr('cx', Sh[0]).attr('cy', Sh[1]).attr('r', 7).attr('fill', COL.blue).attr('stroke', '#fff').attr('stroke-width', 2.2);
      const done = t >= sol.tEnd - 1e-9;
      if (done) { if (sol.returned) { gd.append('circle').attr('cx', Sh[0]).attr('cy', Sh[1]).attr('r', 15).attr('fill', 'none').attr('stroke', COL.aqua).attr('stroke-width', 3); gd.append('text').attr('x', Sh[0]).attr('y', Sh[1] - 20).attr('text-anchor', 'middle').attr('fill', COL.aqua).style('font-weight', 700).style('font-size', '13px').text('returned'); }
        else { gd.append('text').attr('x', Sh[0] + 10).attr('y', Sh[1] + 22).attr('fill', COL.orange).style('font-weight', 700).style('font-size', '13px').text('won directly'); gd.append('line').attr('x1', Opos[0]).attr('y1', Opos[1]).attr('x2', Sh[0]).attr('y2', Sh[1]).attr('stroke', COL.orange).attr('stroke-dasharray', '2 3'); } }
      gd.append('text').attr('x', cm.X(0.4)).attr('y', cm.Y(5.9)).attr('fill', COL.ink).style('font-size', '12px').style('font-weight', 600).text('t = ' + t.toFixed(2) + ' s   (flight ' + sol.T.toFixed(2) + ' s)');
      opponentLinesOnTop(gd, cm);
      panel(sol); timeChart(sol);
    }
    function timeChart(sol) {
      tsvg.selectAll('*').remove(); const Wt = 480, Ht = 290, m = { l: 50, r: 14, t: 14, b: 44 }, xmax = sol.Ld, tmax = Math.max(sol.T, d3.max(sol.s, q => q.need) || 0) * 1.05;
      const x = d3.scaleLinear().domain([0, xmax]).range([m.l, Wt - m.r]), y = d3.scaleLinear().domain([0, Math.min(tmax, 1.6)]).range([Ht - m.b, m.t]).clamp(true);
      axes(tsvg, x, y, { W: Wt, H: Ht, m, xl: 'distance along the flight from the hit point (m)', yl: 'time (s)', xfmt: d3.format('.0f') });
      const xs = q => x(q.u * sol.Ld);
      tsvg.append('path').datum(sol.s).attr('fill', COL.aqua).attr('opacity', 0.28).attr('d', d3.area().defined(q => q.slack >= 0).x(xs).y0(q => y(Math.min(q.need, 1.6))).y1(q => y(Math.min(q.ts, 1.6))));
      tsvg.append('line').attr('x1', x(0)).attr('y1', y(0)).attr('x2', x(xmax)).attr('y2', y(Math.min(sol.T, 1.6))).attr('stroke', COL.blue).attr('stroke-width', 2.4);
      tsvg.append('path').datum(sol.s).attr('fill', 'none').attr('stroke', COL.orange).attr('stroke-width', 2.4).attr('d', d3.line().x(xs).y(q => y(Math.min(q.need, 1.6))));
      tsvg.append('line').attr('x1', x(sol.uNet * sol.Ld)).attr('x2', x(sol.uNet * sol.Ld)).attr('y1', m.t).attr('y2', Ht - m.b).attr('stroke', COL.muted).attr('stroke-dasharray', '3 3'); tsvg.append('text').attr('x', x(sol.uNet * sol.Ld) + 4).attr('y', m.t + 10).attr('fill', COL.muted).style('font-size', '10.5px').text('net');
      tsvg.append('text').attr('x', x(xmax) - 4).attr('y', y(Math.min(sol.T, 1.6)) - 6).attr('text-anchor', 'end').attr('fill', COL.blue).style('font-size', '11px').style('font-weight', 700).text('shuttle arrives');
      tsvg.append('text').attr('x', x(sol.uNet * sol.Ld) + 6).attr('y', y(Math.min(sol.s[0].need, 1.6)) + 14).attr('fill', COL.orange).style('font-size', '11px').style('font-weight', 700).text('opponent needs');
      const u = Math.min(1, Math.min(st.t, sol.tEnd) * st.vs / sol.Ld); tsvg.append('line').attr('x1', x(u * sol.Ld)).attr('x2', x(u * sol.Ld)).attr('y1', m.t).attr('y2', Ht - m.b).attr('stroke', COL.ink).attr('stroke-width', 1.4);
    }
    function panel(sol) {
      info.innerHTML = ''; banner.innerHTML = ''; const p = modelP(sol), cl = clusterName(), cs = k => { const rows = SS.D.clusters.stats[k].all, r = rows.find(z => z.cluster === cl); return r; };
      el(info, 'h2', null, 'What each source says');
      const kv = el(info, 'dl', 'kv'), add = (a, b) => { el(kv, 'dt', null, a); el(kv, 'dd', null, b); };
      const verdict = sol.returned ? '<b style="color:' + COL.aqua + '">returned</b> at ' + sol.tgt.ts.toFixed(2) + ' s, ' + (sol.tgt.slack).toFixed(2) + ' s to spare' : '<b style="color:' + COL.orange + '">won directly</b>: ' + sol.shortM.toFixed(1) + ' m short (' + Math.abs(sol.slack).toFixed(2) + ' s too late)';
      add('Reach check (illustrative)', verdict); add('Reach d', sol.dline.toFixed(2) + ' m from the line of flight'); add('Time slack', (sol.slack >= 0 ? '+' : '') + sol.slack.toFixed(2) + ' s at the best point');
      add('Model (frozen, ' + KINDS[st.kind] + ')', p == null ? 'n/a' : '<b>' + pct(p, 0) + '</b> chance this smash is won directly');
      const a = cs('train'), b = cs('test');
      add('Smashes like this: ' + cl, (a ? pct(a.s2, 1) + ' won directly in ShuttleSet (' + a.s2_n + ')' : 'n/a') + (b ? '; ' + pct(b.s2, 1) + ' in ShuttleSet22 (' + b.s2_n + ')' : ''));
      add('Direction type', meta[cl] ? meta[cl].direction : '');
      if (st.ex && !st.ex.modified) { const e = st.ex; add('What really happened', '<b style="color:' + (e.win ? COL.orange : COL.blue) + '">' + (e.win ? 'won directly' : 'returned') + '</b> (ShuttleSet22; model said ' + pct(e.p, 0) + (e.win ? '' : '. For a returned smash the recorded landing point is where the opponent met the shuttle, so the flight is cut short there') + ')'); }
      el(banner, 'div', 'note', st.ex && !st.ex.modified ? 'A real smash from ShuttleSet22 is loaded. Change the speeds or click the court to turn it into a what-if.' : 'A hypothetical smash. The model and cluster rows use the nearest case in the model’s grid.');
    }
    reset();
    SS.leave = stop;
    SS.sim = { seek: v => { st.t = v; tR.setv(v); draw(); }, state: st };
  }
  SS.register('sim', 'Smash simulator', viewSim, []);
})();
