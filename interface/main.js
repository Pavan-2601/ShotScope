/* ShotScope shell: the tabs, the three global settings (shown only where they apply) and rendering. */
(function () {
  'use strict';
  const { S, views, seg, tip, el } = SS;
  const ORDER = ['overview', 'results', 'findings', 'sim', 'court', 'evidence', 'reach', 'calibration', 'about'];
  views.sort((a, b) => ORDER.indexOf(a[0]) - ORDER.indexOf(b[0]));
  S.tab = 'overview';
  const gl = {};
  SS.render = function () {
    tip.hide(); if (SS.leave) { SS.leave(); SS.leave = null; }
    const root = document.getElementById('view'); root.innerHTML = '';
    const v = views.find(x => x[0] === S.tab);
    document.querySelectorAll('#tabs button').forEach(b => { const on = b.dataset.tab === S.tab; b.classList.toggle('on', on); b.setAttribute('aria-selected', on); });
    Object.keys(gl).forEach(k => { gl[k].style.display = v[3].indexOf(k) >= 0 ? '' : 'none'; });
    document.getElementById('globals').style.display = v[3].length ? '' : 'none';
    v[2](root);
  };
  function build() {
    const g = document.getElementById('globals');
    gl.succ = seg(g, 'Success', [['S2', 'won the point directly'], ['S1', 'shooter won the rally']], S.succ, v => { S.succ = v; SS.render(); });
    gl.season = seg(g, 'Season', [['train', 'ShuttleSet'], ['test', 'ShuttleSet22 (held-out)']], S.season, v => { S.season = v; SS.render(); });
    gl.kind = seg(g, 'Smash', [['all', 'all'], ['smash', 'smash'], ['wrist', 'wrist smash']], S.kind, v => { S.kind = v; SS.render(); });
    const t = document.getElementById('tabs'); t.setAttribute('role', 'tablist');
    views.forEach(v => { const b = el(t, 'button', '', v[1]); b.type = 'button'; b.dataset.tab = v[0]; b.setAttribute('role', 'tab'); b.onclick = () => { S.tab = v[0]; SS.render(); }; });
    SS.render();
  }
  window.ShotScope = { state: S, render: () => SS.render() };            // for testing
  build();
})();
