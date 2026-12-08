/* ShotScope: the overview page, a one-screen summary with links into the detailed views. */
(function () {
  'use strict';
  const { D, S, COL, el, pct } = SS, R = D.results, F = D.findings, ZP = F.evaluation[0];
  const m1 = R.models.find(m => m.key === 'M1'), base = R.models.find(m => m.key === 'BASE'), m0 = R.models.find(m => m.key === 'M0'), b1 = R.models.find(m => m.key === 'B1');
  const f3 = v => (+v).toFixed(3);
  function go(tab, page) { S.tab = tab; if (page) { if (tab === 'results') S.rpage = page; if (tab === 'findings') S.cpage = page; } SS.render(); window.scrollTo({ top: 0 }); }
  function card(parent, title, big, body, links) {
    const c = el(parent, 'div', 'card'); el(c, 'h2', null, title); if (big) el(c, 'div', 'big', big); el(c, 'div', null, body).style.margin = '4px 0 8px';
    const row = el(c, 'div', 'row'); (links || []).forEach(([label, tab, page]) => { const b = el(row, 'button', 'btn', label); b.onclick = () => go(tab, page); }); return c;
  }
  function viewOverview(root) {
    const head = el(root, 'div', 'card');
    el(head, 'h2', null, 'ShotScope in one page');
    el(head, 'p', 'note', 'Does a badminton smash win the point because of where it goes and how far the opponent has to reach? The analysis uses 44 matches (ShuttleSet) to build and tune everything, then scores a frozen model once on 48 held-out matches from a later season (ShuttleSet22). It is a retrospective analysis: it explains what happened given where the smash went.');
    const row = el(root, 'div', 'flex'); row.style.marginBottom = '12px';
    card(row, 'The model, on the held-out season', 'AUC ' + f3(m1.auc),
      'Interval ' + f3(m1.auc_lo) + ' to ' + f3(m1.auc_hi) + ' over ' + R.n_matches + ' matches and ' + R.test_n.toLocaleString() + ' smashes (' + f3(R.train.auc) + ' in cross-validation on ShuttleSet). Log loss ' + f3(m1.ll) + ' against ' + f3(base.ll) + ' for the training win rate, ' + f3(m0.ll) + ' without the flight direction and distance to the line, and ' + f3(b1.ll) + ' for the landing zone alone. It is over-confident (calibration slope ' + (+m1.slope).toFixed(2) + ') because fewer smashes were won directly in the later season (' + pct(R.test_rate, 1) + ' against ' + pct(R.train.rate, 1) + ').',
      [['All test results', 'results'], ['Models compared', 'results', 'models'], ['Findings that hold', 'results', 'findings']]);
    card(row, 'Shot clusters', pct(ZP.rate_min, 1) + ' to ' + pct(ZP.rate_max, 0),
      'Eighteen clusters (hit zone × landing zone) differ far more than chance, keep their direction on the later season (' + ZP.stab_same_dir + ' of ' + ZP.stab_n + '; Kendall tau ' + (+ZP.kendall_tau).toFixed(2) + ') and predict outcomes a little (log loss ' + (+ZP.test_delta).toFixed(3) + ' on ShuttleSet22). The steady message is the direction: smashes that end in the middle almost never win directly (about 3%), straight ones win 5 to 10%, cross-court ones 20 to 31%.',
      [['All cluster findings', 'findings'], ['Stability', 'findings', 'stab'], ['Cluster map', 'findings', 'map']]);
    card(row, 'Smash simulator', null, 'Watch one smash on the court: the shuttle flies, the opponent runs. A simple reach check says whether they can get there; the frozen model gives its probability; the data says how often smashes like this one won. Replay a real smash from the later season, or build your own.', [['Open the simulator', 'sim']]);
    const ex = el(root, 'div', 'card'); el(ex, 'h2', null, 'Explore the data'); el(ex, 'p', 'note', 'These views let you click through the numbers: they respond to the success definition, season and smash kind at the top.');
    const r2 = el(ex, 'div', 'row'); [['Court: pick an opponent position', 'court'], ['Evidence: how much data is behind a number', 'evidence'], ['Reach: one smash and its distance to the line', 'reach'], ['Calibration: where to trust the probabilities', 'calibration']].forEach(([l, t]) => { const b = el(r2, 'button', 'btn', l); b.onclick = () => go(t); });
    const lim = el(root, 'div', 'card'); el(lim, 'h2', null, 'Read these first');
    const ul = el(lim, 'ul'); ['<b>Retrospective.</b> The flight direction and the opponent’s distance to the line need the landing point, so the model explains smashes; it does not predict them before the hit.',
      '<b>Landing point.</b> For a returned smash the recorded landing point is where the opponent met the shuttle, so landing-based groupings partly reflect the outcome. The main model uses the flight direction, not the landing point.',
      '<b>Held-out season.</b> ShuttleSet22 was scored once with the frozen model; nothing was tuned on it. Strokes with bad court geometry (' + R.n_flagged + ') are kept in the test results and flagged, and left out of position views.',
      '<b>Evidence rule.</b> A rate is shown only with at least ' + D.minCount + ' smashes behind it; under ' + D.thin + ' is marked thin; every rate has a 95% interval.'].forEach(h => el(ul, 'li', null, h));
  }
  SS.register('overview', 'Overview', viewOverview, []);
})();
