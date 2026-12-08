/* ShotScope: all the shot-cluster findings. Numbers come from modeling/run_clusters.py (results/clusters/). */
(function () {
  'use strict';
  const { D, COL, S, SEASON_COL, SUCC, MIN, THIN, el, seg, svgIn, styleAxis, axes, wilson, pct, status, tip, clusterRows, meta, cstat } = SS;
  const F = D.findings, ZP = F.evaluation[0], KM = F.evaluation[1];
  const f3 = v => (v == null ? 'n/a' : (+v).toFixed(3)), sg = (v, d) => (v >= 0 ? '+' : '') + (+v).toFixed(d == null ? 3 : d);
  const PAGES = [['head', 'Headline'], ['map', 'Cluster map'], ['stab', 'Stability'], ['table', 'All clusters'], ['data', 'Data-driven comparison'], ['cav', 'Caveats']];

  function card(parent, title, note) { const c = el(parent, 'div', 'card'); if (title) el(c, 'h2', null, title); if (note) el(c, 'p', 'note', note); return c; }
  function stat(parent, label, big, sub) { const c = el(parent, 'div', 'card'); c.style.flex = '1 1 205px'; el(c, 'div', 'note', label); el(c, 'div', 'big', big); el(c, 'p', 'note', sub).style.marginTop = '4px'; return c; }

  // ------------------------------------------------------------ headline
  function pageHead(root) {
    const row = el(root, 'div', 'flex'); row.style.marginBottom = '12px';
    stat(row, 'Do the 18 clusters differ?', pct(ZP.rate_min, 1) + ' to ' + pct(ZP.rate_max, 0), 'share won directly across clusters (overall ' + pct(ZP.overall, 1) + '). Within-match permutation p = ' + (+ZP.perm_p).toFixed(3) + '; chi-square p = ' + (+ZP.chi2_p).toExponential(0) + '.');
    stat(row, 'Do they predict anything?', sg(ZP.cv_delta) + ' log loss', 'a model that only knows the cluster, against the overall rate. Grouped cross-validation ' + sg(ZP.cv_lo) + ' to ' + sg(ZP.cv_hi) + '; frozen on ShuttleSet22 ' + sg(ZP.test_delta) + ' (' + sg(ZP.test_lo) + ' to ' + sg(ZP.test_hi) + ').');
    stat(row, 'Do they hold on ShuttleSet22?', ZP.stab_same_dir + ' of ' + ZP.stab_n, 'keep the same direction against the overall rate; ' + ZP.stab_clear_both + ' are clearly above or below it in both seasons. Kendall tau ' + (+ZP.kendall_tau).toFixed(2) + ', Spearman ' + (+ZP.spearman).toFixed(2) + '; only ' + ZP.top3_overlap + ' of the top 3 are shared.');
    stat(row, 'S1 versus S2', 'tau ' + (+ZP.s1s2_tau_tr).toFixed(2) + ' / ' + (+ZP.s1s2_tau_te).toFixed(2), 'rank agreement of the clusters under “shooter won the rally” and “won the point directly” (training / test); ' + ZP.s1s2_top3_tr + ' of the top 3 shared in both seasons.');

    const c = card(root, 'The steady story: five direction types', 'The ranking of single clusters moves a little between seasons, so the 18 clusters are grouped by where the smash went. Bars are 95% intervals; the order is the same in both seasons at the bottom and top.');
    const dirs = ['to the middle', 'from the middle to the middle', 'straight', 'from the middle to a side', 'cross-court'], g = F.groups.filter(r => r.grouping === 'direction');
    const W = 900, H = 78 + dirs.length * 38, m = { l: 230, r: 30, t: 24 }, svg = svgIn(c, W, H), x = d3.scaleLinear().domain([0, 0.4]).range([m.l, W - m.r]);
    styleAxis(svg.append('g').attr('transform', 'translate(0,' + (H - 40) + ')').call(d3.axisBottom(x).ticks(8).tickFormat(d3.format('.0%'))));
    svg.append('text').attr('x', (m.l + W - m.r) / 2).attr('y', H - 8).attr('text-anchor', 'middle').attr('fill', COL.muted).style('font-size', '12px').text('share of smashes won directly');
    dirs.forEach((d, i) => { const y = m.t + i * 38; svg.append('text').attr('x', m.l - 10).attr('y', y + 4).attr('text-anchor', 'end').attr('fill', COL.ink).style('font-size', '12.5px').text(d);
      [['ShuttleSet', COL.blue, -8], ['ShuttleSet22', COL.orange, 8]].forEach(([sn, col, off]) => { const r = g.find(z => z.group === d && z.season === sn); if (!r) return;
        svg.append('line').attr('x1', x(r.s2_lo)).attr('x2', x(r.s2_hi)).attr('y1', y + off).attr('y2', y + off).attr('stroke', col).attr('stroke-width', 2.6).attr('stroke-linecap', 'round');
        svg.append('circle').attr('cx', x(r.s2_rate)).attr('cy', y + off).attr('r', 5.5).attr('fill', col).on('mousemove', ev => tip.show('<b>' + d + '</b> (' + sn + ')<br>' + r.s2_n + ' smashes, ' + r.won + ' won directly<br>' + pct(r.s2_rate, 1) + ' (' + pct(r.s2_lo, 1) + ' to ' + pct(r.s2_hi, 1) + ')', ev)).on('mouseleave', tip.hide);
        svg.append('text').attr('x', x(r.s2_hi) + 8).attr('y', y + off + 4).attr('fill', col).style('font-size', '11px').style('font-weight', 700).text(pct(r.s2_rate, 1)); }); });
    [['ShuttleSet (training)', COL.blue], ['ShuttleSet22 (test)', COL.orange]].forEach(([t, col], i) => { svg.append('circle').attr('cx', W - 200).attr('cy', 12 + i * 16).attr('r', 5).attr('fill', col); svg.append('text').attr('x', W - 190).attr('y', 16 + i * 16).attr('fill', COL.ink).style('font-size', '11.5px').text(t); });

    const dp = F.groups.filter(r => r.grouping === 'depth'), c2 = card(root, 'Where it is hit from also matters', 'Smashes hit from mid-court win more often than those from the rear, in both seasons.');
    const t = el(c2, 'table', 't'); t.innerHTML = '<tr><th>hit from</th><th>ShuttleSet</th><th>ShuttleSet22</th></tr>' + ['mid', 'rear'].map(d => '<tr><td>' + d + '-court</td>' + ['ShuttleSet', 'ShuttleSet22'].map(sn => { const r = dp.find(z => z.group === d && z.season === sn); return '<td><b>' + pct(r.s2_rate, 1) + '</b> (' + pct(r.s2_lo, 1) + ' to ' + pct(r.s2_hi, 1) + '), ' + r.s2_n.toLocaleString() + ' smashes</td>'; }).join('') + '</tr>').join('');

    const c3 = card(root, 'What you can say, and what not to');
    const ul = el(c3, 'ul'); [
      '<b>Say:</b> smashes that end in the middle of the court almost never win directly (about 3% in both seasons); cross-court smashes win most (20% in training, 31% in 2022).',
      '<b>Say:</b> the pattern was defined on ShuttleSet and holds, in direction and rough size, on a held-out season.',
      '<b>Do not say:</b> a precise rank of the 18 clusters. A few middle clusters move a lot (for example rear-left to right: 13% then 29%).',
      '<b>Do not say:</b> “aim to the sides and you will win”. These are descriptive rates of what happened, with selection effects, and for a returned smash the recorded landing is where the opponent met it.'].forEach(h => el(ul, 'li', null, h));
  }

  // ------------------------------------------------------------ stability scatter
  function pageStab(root) {
    const c = card(root, 'Stability: each cluster in ShuttleSet and in ShuttleSet22', 'Each dot is a cluster; the cross is its 95% interval in each season. On the diagonal the two seasons agree. Blue: clearly above or below the overall rate in both seasons, in the same direction. Orange: the direction flips. Grey: the rest.');
    const flex = el(c, 'div', 'flex'), L = el(flex, 'div'), Rr = el(flex, 'div'); L.style.flex = '1 1 520px'; Rr.style.flex = '1 1 380px';
    const W = 560, H = 520, m = { l: 56, r: 16, t: 14, b: 46 }, svg = svgIn(L, W, H), mx = 0.46, x = d3.scaleLinear().domain([0, mx]).range([m.l, W - m.r]), y = d3.scaleLinear().domain([0, mx]).range([H - m.b, m.t]);
    axes(svg, x, y, { W, H, m, xl: 'share won directly in ShuttleSet (training)', yl: 'share won directly in ShuttleSet22 (test)', xfmt: d3.format('.0%'), yfmt: d3.format('.0%') });
    svg.append('line').attr('x1', x(0)).attr('y1', y(0)).attr('x2', x(mx)).attr('y2', y(mx)).attr('stroke', COL.ink);
    const col = r => (r.clear_in_both_same_way ? COL.blue : !r.same_direction ? COL.orange : '#8a8984');
    F.stability.forEach(r => {
      svg.append('line').attr('x1', x(r.s2_lo_tr)).attr('x2', x(r.s2_hi_tr)).attr('y1', y(r.s2_rate_te)).attr('y2', y(r.s2_rate_te)).attr('stroke', col(r)).attr('opacity', 0.45);
      svg.append('line').attr('x1', x(r.s2_rate_tr)).attr('x2', x(r.s2_rate_tr)).attr('y1', y(r.s2_lo_te)).attr('y2', y(r.s2_hi_te)).attr('stroke', col(r)).attr('opacity', 0.45);
      svg.append('circle').attr('cx', x(r.s2_rate_tr)).attr('cy', y(r.s2_rate_te)).attr('r', 6).attr('fill', col(r)).attr('stroke', '#fff').attr('stroke-width', 1.5)
        .on('mousemove', ev => tip.show('<b>' + r.cluster + '</b><br>training ' + pct(r.s2_rate_tr, 1) + ' (' + r.s2_n_tr + ' smashes)<br>test ' + pct(r.s2_rate_te, 1) + ' (' + r.s2_n_te + ' smashes)<br>' + (r.same_direction ? 'same direction' : '<b>direction flips</b>') + '; intervals ' + (r.intervals_overlap ? 'overlap' : 'do not overlap'), ev)).on('mouseleave', tip.hide);
      if (Math.abs(r.s2_rate_te - r.s2_rate_tr) > 0.075) svg.append('text').attr('x', x(r.s2_rate_tr) + 9).attr('y', y(r.s2_rate_te) + 4).attr('fill', COL.ink).style('font-size', '10.5px').text(r.cluster);
    });
    const rows = F.stability.slice().sort((a, b) => b.s2_rate_tr - a.s2_rate_tr), t = el(Rr, 'table', 't');
    t.innerHTML = '<tr><th>cluster</th><th>train</th><th>test</th><th>holds?</th></tr>' + rows.map(r => '<tr><td>' + r.cluster + '</td><td>' + pct(r.s2_rate_tr, 1) + '</td><td>' + pct(r.s2_rate_te, 1) + '</td><td style="color:' + col(r) + ';font-weight:600">' + (r.clear_in_both_same_way ? 'clear in both' : !r.same_direction ? 'flips' : r.intervals_overlap ? 'consistent' : 'intervals apart') + '</td></tr>').join('');
    el(c, 'p', 'note', 'Kendall tau ' + (+ZP.kendall_tau).toFixed(2) + ' (p < 0.001) and Spearman ' + (+ZP.spearman).toFixed(2) + ' across the ' + ZP.stab_n + ' clusters that have at least ' + MIN + ' smashes in both seasons; ' + ZP.stab_same_dir + ' keep the same direction, ' + ZP.stab_overlap + ' have overlapping intervals, ' + ZP.stab_clear_both + ' are clearly above or below the overall rate in both.').style.marginTop = '8px';
  }

  // ------------------------------------------------------------ all clusters (table)
  function pageTable(root) {
    const c = card(root, 'Every cluster, both seasons', 'Counts and rates for the success definition chosen above (' + SUCC[S.succ] + '). Click a column heading to sort. Rates under ' + MIN + ' smashes would be hidden; none of the 18 clusters is that small in the full data.');
    const tr = clusterRows('train'), te = {}; clusterRows('test').forEach(r => { te[r.cluster] = r; });
    let rows = tr.map(r => ({ c: r.cluster, dir: meta[r.cluster].direction, a: cstat(r), b: cstat(te[r.cluster]), ea: r.err_share, eb: te[r.cluster].err_share, d: r.mean_d }));
    let key = 'a', asc = false;
    const holder = el(c, 'div'); draw();
    function draw() {
      const val = r => key === 'c' ? r.c : key === 'dir' ? r.dir : key === 'a' ? r.a.rate : key === 'b' ? r.b.rate : key === 'diff' ? r.b.rate - r.a.rate : key === 'na' ? r.a.n : r.d;
      rows.sort((p, q) => (val(p) > val(q) ? 1 : -1) * (asc ? 1 : -1)); holder.innerHTML = '';
      const t = el(holder, 'table', 't'), head = [['c', 'cluster'], ['dir', 'direction'], ['na', 'smashes (train)'], ['a', 'train rate'], ['b', 'test rate'], ['diff', 'test − train'], ['d', 'mean d (train)']];
      const tr_ = el(t, 'tr'); head.forEach(([k, l]) => { const th = el(tr_, 'th', null, l + (k === key ? (asc ? ' ▲' : ' ▼') : '')); th.style.cursor = 'pointer'; th.onclick = () => { if (key === k) asc = !asc; else { key = k; asc = k === 'c' || k === 'dir'; } draw(); }; });
      rows.forEach(r => { const rr = el(t, 'tr'), ci = v => (status(v.n) === 'hollow' ? 'n/a' : '<b>' + pct(v.rate, 1) + '</b> <span style="color:#52514e">(' + pct(v.lo, 0) + '–' + pct(v.hi, 0) + ', n=' + v.n + ')</span>');
        rr.innerHTML = '<td>' + r.c + '</td><td>' + r.dir + '</td><td>' + r.a.n + '</td><td>' + ci(r.a) + '</td><td>' + ci(r.b) + '</td><td style="color:' + (Math.abs(r.b.rate - r.a.rate) > 0.075 ? COL.orange : COL.ink) + '">' + sg(100 * (r.b.rate - r.a.rate), 1) + ' pts</td><td>' + r.d.toFixed(2) + ' m</td>'; });
    }
  }

  // ------------------------------------------------------------ data-driven comparison
  function pageData(root) {
    const c = card(root, 'Data-driven clusters: a comparison, not the main result', 'The zone-pair clusters use the annotated court zones. As a check, clusters were also found from the coordinates alone (hit and landing, in metres), fitted on ShuttleSet and then applied unchanged to ShuttleSet22.');
    const r = KM, sel = F.kmeans_selection, ari = (sel.find(z => z.chosen) || {}).ari_vs_zone_pair;
    const flex = el(c, 'div', 'flex'); [['k-means, ' + (sel.find(z => z.chosen) || {}).k + ' clusters', 'chosen by silhouette (' + f3((sel.find(z => z.chosen) || {}).silhouette) + ')'], ['Differ more than chance', 'permutation p = ' + (+r.perm_p).toFixed(3)], ['Same direction on ShuttleSet22', r.stab_same_dir + ' of ' + r.stab_n + ' (Kendall tau ' + (+r.kendall_tau).toFixed(2) + ', p = ' + (+r.kendall_p).toFixed(2) + ')'], ['Agreement with the zone-pair clusters', 'adjusted Rand index ' + (+ari).toFixed(2)]]
      .forEach(([a, b]) => stat(flex, a, '', b).querySelector('.big').remove());
    const c2 = card(root, 'k-means clusters', 'Few and coarse (6 clusters). Predictive value is smaller than the zone-pair clusters: ' + sg(r.cv_delta) + ' log loss in cross-validation (' + sg(r.cv_lo) + ' to ' + sg(r.cv_hi) + ') and ' + sg(r.test_delta) + ' on ShuttleSet22.');
    const te = {}; F.kmeans_test.forEach(z => { te[z.cluster] = z; });
    const t = el(c2, 'table', 't'); t.innerHTML = '<tr><th>cluster</th><th>smashes (train)</th><th>train rate</th><th>smashes (test)</th><th>test rate</th></tr>' + F.kmeans_train.slice().sort((a, b) => b.s2_rate - a.s2_rate).map(z => { const o = te[z.cluster] || {};
      return '<tr><td>' + z.cluster + '</td><td>' + z.smashes + '</td><td>' + (z.s2_n < MIN ? 'n/a' : '<b>' + pct(z.s2_rate, 1) + '</b> (' + pct(z.s2_lo, 0) + '–' + pct(z.s2_hi, 0) + ')') + '</td><td>' + (o.smashes || 0) + '</td><td>' + (o.s2_n >= MIN ? '<b>' + pct(o.s2_rate, 1) + '</b> (' + pct(o.s2_lo, 0) + '–' + pct(o.s2_hi, 0) + ')' : 'n/a') + '</td></tr>'; }).join('');
    const c3 = card(root, 'HDBSCAN: a negative result', 'The planned density-based method found almost no structure: the coordinates sit on a narrow band, so it returns one giant cluster or, with the finest setting, labels almost half of the strokes noise.');
    const t3 = el(c3, 'table', 't'); t3.innerHTML = '<tr><th>cluster selection</th><th>min. cluster size</th><th>clusters found</th><th>share labelled noise</th></tr>' + F.hdbscan.map(z => '<tr><td>' + z.selection + '</td><td>' + z.min_cluster_size + '</td><td>' + z.clusters + '</td><td>' + pct(z.noise_share, 0) + '</td></tr>').join('');
  }

  // ------------------------------------------------------------ caveats
  function pageCav(root) {
    const c = card(root, 'Caveats for the cluster findings');
    const ul = el(c, 'ul'); [
      '<b>Retrospective, not predictive.</b> The clusters describe what happened given where the smash went. They do not say what a player should do before hitting.',
      '<b>The landing zone of a returned smash is where the opponent met it.</b> So “to the middle” partly reflects the opponent reaching the shuttle there. The effect on the cluster pattern is not removed here; read the middle result as “smashes that end in the middle are almost always returned”.',
      '<b>Selection.</b> Players smash when it suits them; the clusters mix the quality of the shot with the situation it was played in.',
      '<b>Sample size.</b> 18 clusters from about 3,600 labelled smashes in training and 4,900 in the test season; a few clusters have fewer than 100 smashes in a season, so single-cluster numbers carry wide intervals.',
      '<b>A season shift.</b> ShuttleSet22 has more women (about 41% of smashes against 20%) and a lower overall direct-win rate (12.2% against 14.6%); some of the cluster differences between seasons may come from that mix.',
      '<b>Held-out use.</b> The clusters were defined on ShuttleSet only. ShuttleSet22 was used to ask whether the same clusters keep the same direction (research question 3), never to choose them.'].forEach(h => el(ul, 'li', null, h));
  }

  function viewFindings(root) {
    const top = card(root, 'Shot-cluster findings', 'Eighteen zone-pair clusters (six hit zones × three landing zones), defined on ShuttleSet and applied unchanged to ShuttleSet22. The cluster map follows the success definition and smash kind chosen above.');
    const row = el(top, 'div', 'row'), body = el(root, 'div');
    seg(row, 'Page', PAGES, S.cpage || 'head', v => { S.cpage = v; draw(); });
    function draw() { body.innerHTML = ''; const p = S.cpage || 'head'; (p === 'head' ? pageHead : p === 'map' ? SS.clusterMap : p === 'stab' ? pageStab : p === 'table' ? pageTable : p === 'data' ? pageData : pageCav)(body); }
    draw();
  }
  SS.register('findings', 'Cluster findings', viewFindings, ['succ', 'season', 'kind']);
})();
