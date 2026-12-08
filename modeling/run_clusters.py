"""Shot clusters: define on ShuttleSet, evaluate on ShuttleSet and (descriptively) on ShuttleSet22.

    python modeling/run_clusters.py

Writes modeling/results/clusters/ (tables, a figure and CLUSTER_RESULTS.md). The cluster definitions use ShuttleSet only; ShuttleSet22 is
only used to ask whether the same clusters keep the same direction of effect (research question 3), never to choose anything.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import clusters as C  # noqa: E402
import evaluate_test as ET  # noqa: E402
import features as F  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

OUT = HERE / 'results' / 'clusters'
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(2026)

tr = F.build_frame('train')
te = F.build_frame('test')                       # every smash-type stroke (cluster outcomes use all labelled results)
te = te[~((te.player_name == ET.EXCLUDED_PLAYER) | (te.opponent_name == ET.EXCLUDED_PLAYER))].reset_index(drop=True)
print(f'training {len(tr):,} smash-type strokes; test {len(te):,} (smashes involving {ET.EXCLUDED_PLAYER} left out)')
top = lambda s, k=3: set(s.sort_values(ascending=False).index[:k])


def smooth_rate(k, n, p0, a=10.0):
    return (k + a * p0) / (n + a)


def evaluate_set(name, lab_tr, lab_te):
    """Everything we want to know about one cluster definition. Returns a dict of results and the two summary tables."""
    S_tr, S_te = C.summarise(tr, lab_tr, 'ShuttleSet'), C.summarise(te, lab_te, 'ShuttleSet22')
    R = {'name': name, 'n_clusters': len(S_tr), 'coverage_tr': float((lab_tr != '').mean()), 'coverage_te': float((lab_te != '').mean())}
    # -- do the clusters differ more than chance? (within-match permutation, so match effects are kept)
    d = tr[(lab_tr != '') & tr.smash_result.isin(['won_directly', 'returned'])].assign(cluster=lab_tr, win=lambda x: (x.smash_result == 'won_directly').astype(int)).reset_index(drop=True)
    R['chi2_p'] = float(stats.chi2_contingency(pd.crosstab(d.cluster, d.win))[1])
    spread = lambda x: float((x.groupby('cluster').win.agg(['mean', 'size']).pipe(lambda g: (g['size'] * (g['mean'] - x.win.mean()) ** 2).sum()) / len(x)))
    obs, perm = spread(d), []
    for _ in range(1000):
        sh = d.copy()
        sh['cluster'] = d.groupby('video').cluster.transform(lambda s: rng.permutation(s.values))
        perm.append(spread(sh))
    R['perm_p'] = float((np.sum(np.array(perm) >= obs) + 1) / (len(perm) + 1))
    ok = S_tr[S_tr.s2_n >= C.THIN]
    R['rate_min'], R['rate_max'], R['overall'] = float(ok.s2_rate.min()), float(ok.s2_rate.max()), float(d.win.mean())
    # -- predictive value of the cluster rate: grouped CV on ShuttleSet, then frozen training rates on ShuttleSet22
    vids = d.video.unique()
    fold_of = {v: i % 10 for i, v in enumerate(rng.permutation(vids))}
    f = d.video.map(fold_of).values
    p_cv = np.zeros(len(d))
    for i in range(10):
        a, b = f != i, f == i
        p0 = d.win[a].mean()
        g = d[a].groupby('cluster').win.agg(['sum', 'count'])
        p_cv[b] = d.cluster[b].map({c: smooth_rate(r['sum'], r['count'], p0) for c, r in g.iterrows()}).fillna(p0).values
    base_cv = np.full(len(d), d.win.mean())
    dl = ET.point_loss(d.win.values, p_cv) - ET.point_loss(d.win.values, base_cv)
    R['cv_delta'], (R['cv_lo'], R['cv_hi']) = float(dl.mean()), ET.Boot(d.video.values).ci(dl)
    g_all = d.groupby('cluster').win.agg(['sum', 'count'])
    rates = {c: smooth_rate(r['sum'], r['count'], d.win.mean()) for c, r in g_all.iterrows()}
    t = te[(lab_te != '') & te.smash_result.isin(['won_directly', 'returned'])].assign(cluster=lab_te, win=lambda x: (x.smash_result == 'won_directly').astype(int)).reset_index(drop=True)
    p_t = t.cluster.map(rates).fillna(d.win.mean()).values
    dt = ET.point_loss(t.win.values, p_t) - ET.point_loss(t.win.values, np.full(len(t), d.win.mean()))
    R['test_delta'], (R['test_lo'], R['test_hi']) = float(dt.mean()), ET.Boot(t.video.values).ci(dt)
    # -- stability across seasons
    M = S_tr.merge(S_te, on='cluster', suffixes=('_tr', '_te'))
    M = M[(M.s2_n_tr >= C.MIN_COUNT) & (M.s2_n_te >= C.MIN_COUNT)].copy()
    ov_tr, ov_te = S_tr.won_directly.sum() / S_tr.s2_n.sum(), S_te.won_directly.sum() / S_te.s2_n.sum()
    M['same_direction'] = (M.s2_rate_tr >= ov_tr) == (M.s2_rate_te >= ov_te)
    M['intervals_overlap'] = (M.s2_lo_tr <= M.s2_hi_te) & (M.s2_lo_te <= M.s2_hi_tr)
    M['clear_in_both_same_way'] = ((M.s2_lo_tr > ov_tr) & (M.s2_lo_te > ov_te)) | ((M.s2_hi_tr < ov_tr) & (M.s2_hi_te < ov_te))
    R['stab_n'] = len(M)
    if len(M) >= 3:
        R['stab_same_dir'], R['stab_overlap'], R['stab_clear_both'] = int(M.same_direction.sum()), int(M.intervals_overlap.sum()), int(M.clear_in_both_same_way.sum())
        R['kendall_tau'], R['kendall_p'] = C.tau(M.s2_rate_tr.values, M.s2_rate_te.values)
        R['spearman'] = float(stats.spearmanr(M.s2_rate_tr, M.s2_rate_te).statistic)
        Mi = M.set_index('cluster')
        R['top3_overlap'] = len(top(Mi.s2_rate_tr) & top(Mi.s2_rate_te))
    # -- S1 vs S2 agreement
    for season, S in (('tr', S_tr), ('te', S_te)):
        s = S[(S.s2_n >= C.MIN_COUNT) & (S.s1_n >= C.MIN_COUNT)].set_index('cluster')
        if len(s) >= 3:
            R[f's1s2_tau_{season}'] = C.tau(s.s2_rate.values, s.s1_rate.values)[0]
            R[f's1s2_top3_{season}'] = len(top(s.s2_rate) & top(s.s1_rate))
    return R, S_tr, S_te, M


# ------------------------------------------------------------------ 1. zone-pair clusters (the main, interpretable set)
zp_tr, zp_te = C.zone_pair(tr), C.zone_pair(te)
R_zp, S_tr, S_te, M = evaluate_set('zone-pair (origin zone x landing zone)', zp_tr, zp_te)
meta = C.zone_pair_table().set_index('cluster')
for S in (S_tr, S_te):
    for col in ('direction', 'depth'):
        S[col] = S.cluster.map(meta[col])
S_tr.to_csv(OUT / 'zone_pair_clusters_shuttleset.csv', index=False)
S_te.to_csv(OUT / 'zone_pair_clusters_shuttleset22.csv', index=False)
M.to_csv(OUT / 'zone_pair_stability.csv', index=False)
print(S_tr[['cluster', 'direction', 'smashes', 's2_n', 's2_rate', 's2_lo', 's2_hi', 'error_share', 's1_rate', 'evidence']].sort_values('s2_rate', ascending=False).round(3).to_string(index=False))

# ------------------------------------------------------------------ 2. data-driven comparison: k-means (HDBSCAN is reported as a negative result)
km = C.fit_kmeans(tr)
kn = C.kmeans_names(km)
k_tr, k_te = C.assign_kmeans(tr, km).map(lambda c: kn.get(c, '')), C.assign_kmeans(te, km).map(lambda c: kn.get(c, ''))
R_km, K_tr, K_te, KM = evaluate_set(f'k-means, k={km["k"]} (silhouette {km["silhouette"][km["k"]]:.2f})', k_tr, k_te)
K_tr.to_csv(OUT / 'kmeans_clusters_shuttleset.csv', index=False)
K_te.to_csv(OUT / 'kmeans_clusters_shuttleset22.csv', index=False)
both = (zp_tr != '') & (k_tr != '')
ari = adjusted_rand_score(zp_tr[both], k_tr[both])
pd.DataFrame([{'k': k, 'silhouette': v, 'chosen': k == km['k'], 'ari_vs_zone_pair': ari if k == km['k'] else None} for k, v in km['silhouette'].items()]).to_csv(OUT / 'kmeans_selection.csv', index=False)
print(f'\nk-means: k = {km["k"]} chosen by silhouette {({k: round(v, 2) for k, v in km["silhouette"].items()})}; agreement with zone-pair clusters (adjusted Rand) {ari:.2f}')
print(K_tr[['cluster', 'smashes', 's2_n', 's2_rate', 's2_lo', 's2_hi', 'evidence']].sort_values('s2_rate', ascending=False).round(3).to_string(index=False))

hd = []
for sel in ('eom', 'leaf'):
    for mcs in (20, 40, 60):
        from sklearn.cluster import HDBSCAN
        ok = tr[C.COORD].notna().all(axis=1)
        l = HDBSCAN(min_cluster_size=mcs, min_samples=5 if mcs < 60 else 15, cluster_selection_method=sel).fit(tr.loc[ok, C.COORD].to_numpy()).labels_
        hd.append({'selection': sel, 'min_cluster_size': mcs, 'clusters': len(set(l)) - (1 if -1 in l else 0), 'noise_share': float((l == -1).mean())})
HD = pd.DataFrame(hd)
HD.to_csv(OUT / 'hdbscan_attempts.csv', index=False)
print('\nHDBSCAN attempts (negative result):')
print(HD.round(3).to_string(index=False))

# the five direction types (a coarser, more robust summary of the 18 zone-pair clusters) and the two depths of the hit
grp_rows = []
for key in ('direction', 'depth'):
    for season, S in (('ShuttleSet', S_tr), ('ShuttleSet22', S_te)):
        g = S.groupby(key).agg(smashes=('smashes', 'sum'), s2_n=('s2_n', 'sum'), won=('won_directly', 'sum')).reset_index().rename(columns={key: 'group'})
        g['grouping'], g['season'] = key, season
        g['s2_rate'] = g.won / g.s2_n
        g[['s2_lo', 's2_hi']] = [C.wilson(w, n) for w, n in zip(g.won, g.s2_n)]
        grp_rows.append(g)
GRP = pd.concat(grp_rows)[['grouping', 'season', 'group', 'smashes', 's2_n', 'won', 's2_rate', 's2_lo', 's2_hi']]
GRP.to_csv(OUT / 'direction_and_depth_groups.csv', index=False)
print('\ndirection and depth groups:')
print(GRP.round(3).to_string(index=False))

SUMMARY = pd.DataFrame([R_zp, R_km])
SUMMARY.to_csv(OUT / 'cluster_evaluation_summary.csv', index=False)
for R in (R_zp, R_km):
    print(f"\n[{R['name']}] {R['n_clusters']} clusters, coverage {R['coverage_tr']:.0%}/{R['coverage_te']:.0%} (train/test)")
    print(f"  differ more than chance: chi-square p {R['chi2_p']:.2g}, within-match permutation p {R['perm_p']:.4f}; rates {R['rate_min']:.1%} to {R['rate_max']:.1%} (overall {R['overall']:.1%})")
    print(f"  cluster-rate model vs overall rate, log loss: grouped CV {R['cv_delta']:+.4f} ({R['cv_lo']:+.4f} to {R['cv_hi']:+.4f}); frozen on ShuttleSet22 {R['test_delta']:+.4f} ({R['test_lo']:+.4f} to {R['test_hi']:+.4f})")
    if 'stab_same_dir' in R:
        print(f"  stability on ShuttleSet22: {R['stab_n']} clusters in both seasons; same direction {R['stab_same_dir']}/{R['stab_n']}, intervals overlap {R['stab_overlap']}/{R['stab_n']}, clearly above/below in both {R['stab_clear_both']}; Kendall tau {R['kendall_tau']:.2f} (p={R['kendall_p']:.3f}), Spearman {R['spearman']:.2f}, top-3 overlap {R['top3_overlap']}/3")
    print(f"  S1 vs S2 across clusters: Kendall tau {R.get('s1s2_tau_tr', np.nan):.2f} (training), {R.get('s1s2_tau_te', np.nan):.2f} (test); top-3 overlap {R.get('s1s2_top3_tr')}/3, {R.get('s1s2_top3_te')}/3")

# ------------------------------------------------------------------ 3. figure
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
BLUE, ORANGE, GRID = '#2a78d6', '#eb6834', '#d9d8d3'
plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': GRID, 'axes.grid': True, 'grid.color': GRID, 'font.size': 9})
order = S_tr.sort_values('s2_rate').cluster.tolist()
ov_tr, ov_te = S_tr.won_directly.sum() / S_tr.s2_n.sum(), S_te.won_directly.sum() / S_te.s2_n.sum()
fig, ax = plt.subplots(1, 2, figsize=(15.5, 6.4), gridspec_kw={'width_ratios': [1.15, 1]})
for off, S, col, lab_ in ((-0.17, S_tr, BLUE, 'ShuttleSet (training)'), (0.17, S_te, ORANGE, 'ShuttleSet22 (test)')):
    s = S.set_index('cluster').reindex(order)
    y = np.arange(len(order)) + off
    thin = s.s2_n < C.MIN_COUNT
    ax[0].hlines(y[~thin.values], s.s2_lo[~thin], s.s2_hi[~thin], color=col, lw=2)
    ax[0].plot(s.s2_rate[~thin], y[~thin.values], 'o', color=col, ms=6, label=lab_)
    ax[0].plot(s.s2_rate[thin], y[thin.values], 'o', mfc='white', mec=col, ms=6)
ax[0].axvline(ov_tr, color=BLUE, ls=':')
ax[0].axvline(ov_te, color=ORANGE, ls=':')
ax[0].set_yticks(np.arange(len(order)))
ax[0].set_yticklabels([f'{c}  ({meta.direction[c]}, n={int(S_tr.set_index("cluster").s2_n[c])})' for c in order], fontsize=8)
ax[0].set(xlabel='share of smashes won directly (95% interval); dotted = overall rate', title='Zone-pair clusters: training vs test')
ax[0].legend(frameon=False, loc='lower right')
ax[1].set_aspect('equal')
ax[1].add_patch(plt.Rectangle((0, 0), 13.4, 6.1, fc='#a7cfb3', ec='white', lw=2))
for x in (0.76, 4.72, 8.68, 12.64):
    ax[1].plot([x, x], [0, 6.1], color='white', lw=1.4)
ax[1].plot([6.7, 6.7], [-0.3, 6.4], color='#2b2b2b', lw=3)
cmap = plt.get_cmap('Blues')
g = tr[zp_tr != ''].assign(cluster=zp_tr)
cen = g.groupby('cluster')[['hit_x_m', 'hit_y_m', 'land_x_m', 'land_y_m']].mean()
Sx = S_tr.set_index('cluster')
for c, r in cen.iterrows():
    ax[1].annotate('', xy=(r.land_y_m, r.land_x_m), xytext=(r.hit_y_m, r.hit_x_m), arrowprops=dict(arrowstyle='-|>', lw=0.7 + 2.6 * Sx.smashes[c] / S_tr.smashes.max(), color=cmap(min(1, 0.35 + 2.0 * Sx.s2_rate[c])), alpha=0.85, shrinkA=0, shrinkB=0))
ax[1].set(xlim=(-0.8, 14.2), ylim=(6.5, -0.7), title='Mean flight of each cluster (ShuttleSet): darker = more won directly', xlabel='length of the court (m), shooter on the left', ylabel='width (m)')
ax[1].grid(False)
plt.tight_layout()
fig.savefig(OUT / 'zone_pair_clusters.png', dpi=130)
plt.close(fig)

# ------------------------------------------------------------------ 4. report
md = lambda df: '\n'.join(['| ' + ' | '.join(df.columns) + ' |', '|' + '---|' * len(df.columns)] + ['| ' + ' | '.join('' if (isinstance(v, float) and v != v) else (f'{v:.3f}' if isinstance(v, float) else str(v)) for v in r) + ' |' for r in df.itertuples(index=False)])
L = ['# Shot clusters', '', 'Defined on ShuttleSet only; applied unchanged to ShuttleSet22. Minimum count %d; "thin evidence" below %d.' % (C.MIN_COUNT, C.THIN), '',
     '## Evaluation of the two cluster sets', '', md(SUMMARY.round(4)), '', '## Zone-pair clusters, ShuttleSet', '',
     md(S_tr.sort_values('s2_rate', ascending=False)[['cluster', 'direction', 'smashes', 's2_n', 's2_rate', 's2_lo', 's2_hi', 'error_share', 's1_rate', 'evidence']].round(3)), '',
     '## Zone-pair clusters, ShuttleSet22', '', md(S_te.sort_values('s2_rate', ascending=False)[['cluster', 'smashes', 's2_n', 's2_rate', 's2_lo', 's2_hi', 'error_share', 's1_rate', 'evidence']].round(3)), '',
     '## HDBSCAN attempts (negative result)', '', md(HD.round(3)), '', f'Agreement between k-means and zone-pair clusters (adjusted Rand index): {ari:.2f}']
(OUT / 'CLUSTER_RESULTS.md').write_text('\n'.join(L), encoding='utf-8')
print(f'\nwritten to {OUT}')
