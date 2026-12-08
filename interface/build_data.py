"""Build the data file for the ShotScope interface (interface/data/shotscope_data.js).

    python interface/build_data.py

Everything the interface shows is computed here from the cleaned tables, the frozen model and the shot clusters:
  * aggregated counts on a 0.5 m grid of the opponent's half (per season, smash kind and success definition), not stroke rows
  * zone-pair cluster tables (counts, rates, intervals, calibration)
  * the d curve (counts by reach bin), reliability bins for the frozen model, and a few example smashes for the reach view
ShuttleSet predictions are out-of-fold (a model that never saw the match); ShuttleSet22 predictions come from the frozen model.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / 'modeling'))
import clusters as C  # noqa: E402
import evaluate_test as ET  # noqa: E402
import features as F  # noqa: E402
import final_model as FM  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CELL, NX, NY, Y0 = 0.5, 13, 14, 6.7          # grid of the opponent's half: x 0 to 6.5, y 6.7 to 13.7 (court ends at 13.4)
KINDS = {'all': None, 'smash': 'smash', 'wrist': 'wrist smash'}
D_EDGES = [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 99]
rng = np.random.default_rng(11)


def r(x, n=4):
    return None if x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x)) else round(float(x), n)


# ------------------------------------------------------------------ data
bundle = FM.load()
tr_all = F.build_frame('train')
tr_use = FM.training_frame()
p_cv = pd.Series(ET.train_cv_reference(tr_use), index=pd.MultiIndex.from_arrays([tr_use.rally_id, tr_use.ball_round]))
tr_all['p'] = pd.MultiIndex.from_arrays([tr_all.rally_id, tr_all.ball_round]).map(p_cv.to_dict().get)
te_all = F.build_frame('test')
te_all = te_all[~((te_all.player_name == ET.EXCLUDED_PLAYER) | (te_all.opponent_name == ET.EXCLUDED_PLAYER))].reset_index(drop=True)
te_all['p'] = np.nan
lab = te_all.S2_won_directly.notna() & te_all.smash_kind.isin(FM.KINDS)
te_all.loc[lab, 'p'] = FM.predict(te_all[lab], bundle)
te_all['flagged'] = ~te_all.geometry_ok.astype(bool) | ~te_all.has_reach_inputs.astype(bool)
tr_all['flagged'] = False
SEASONS = {'train': tr_all, 'test': te_all}
for d in SEASONS.values():
    d['cluster'] = C.zone_pair(d)
    d['y2'] = d.S2_won_directly
    d['y1'] = d.S1_rally_won
print({k: len(v) for k, v in SEASONS.items()}, 'strokes;', int(te_all.flagged.sum()), 'flagged test strokes (kept out of position views)')

# ------------------------------------------------------------------ opponent-position grids
grid = {}
for season, d in SEASONS.items():
    grid[season] = {}
    pos = d[np.isfinite(d.opp_x_m) & np.isfinite(d.opp_y_m) & ~d.flagged & (d.opp_y_m >= Y0) & (d.opp_x_m >= 0)]
    for kname, kind in KINDS.items():
        g = pos if kind is None else pos[pos.smash_kind == kind]
        grid[season][kname] = {}
        for succ, col in (('S2', 'y2'), ('S1', 'y1')):
            s = g[g[col].notna()]
            ix = np.clip((s.opp_x_m // CELL).astype(int), 0, NX - 1)
            iy = np.clip(((s.opp_y_m - Y0) // CELL).astype(int), 0, NY - 1)
            flat = ix * NY + iy
            n = np.bincount(flat, minlength=NX * NY)
            k = np.bincount(flat, weights=s[col].values, minlength=NX * NY)
            hp = s.p.notna() if succ == 'S2' else pd.Series(False, index=s.index)
            npred = np.bincount(flat[hp.values], minlength=NX * NY) if hp.any() else np.zeros(NX * NY)
            spred = np.bincount(flat[hp.values], weights=s.p[hp].values, minlength=NX * NY) if hp.any() else np.zeros(NX * NY)
            grid[season][kname][succ] = {'n': n.astype(int).tolist(), 'k': k.astype(int).tolist(), 'np': npred.astype(int).tolist(), 'sp': [r(v, 3) for v in spred]}

# ------------------------------------------------------------------ reach curve (counts by d bin)
dcurve = {}
for season, d in SEASONS.items():
    dcurve[season] = {}
    pos = d[np.isfinite(d.d_m) & ~d.flagged]
    for kname, kind in KINDS.items():
        g = pos if kind is None else pos[pos.smash_kind == kind]
        dcurve[season][kname] = {}
        for succ, col in (('S2', 'y2'), ('S1', 'y1')):
            s = g[g[col].notna()]
            b = np.digitize(s.d_m.values, D_EDGES) - 1
            b = np.clip(b, 0, len(D_EDGES) - 2)
            dcurve[season][kname][succ] = {'n': np.bincount(b, minlength=len(D_EDGES) - 1).tolist(), 'k': np.bincount(b, weights=s[col].values, minlength=len(D_EDGES) - 1).astype(int).tolist()}

# ------------------------------------------------------------------ clusters
meta = C.zone_pair_table().set_index('cluster')
cen = tr_all[tr_all.cluster != ''].groupby('cluster')[['hit_x_m', 'hit_y_m', 'land_x_m', 'land_y_m']].mean()
clusters = {'meta': [{'cluster': c, 'origin': meta.origin[c], 'landing': meta.landing[c], 'direction': meta.direction[c], 'depth': meta.depth[c],
                      'hit': [r(cen.hit_y_m[c], 2), r(cen.hit_x_m[c], 2)], 'land': [r(cen.land_y_m[c], 2), r(cen.land_x_m[c], 2)]} for c in meta.index], 'stats': {}}
for season, d in SEASONS.items():
    clusters['stats'][season] = {}
    for kname, kind in KINDS.items():
        g = d if kind is None else d[d.smash_kind == kind]
        S = C.summarise(g, g.cluster, season)
        rows = []
        for _, s in S.iterrows():
            gg = g[(g.cluster == s.cluster) & g.y2.notna() & g.p.notna()]
            rows.append({'cluster': s.cluster, 'n': int(s.smashes), 'won': int(s.won_directly), 'ret': int(s.returned), 'err': int(s.shooter_error), 's2_n': int(s.s2_n),
                         's2': r(s.s2_rate), 's2_lo': r(s.s2_lo), 's2_hi': r(s.s2_hi), 's1_n': int(s.s1_n), 's1': r(s.s1_rate), 's1_lo': r(s.s1_lo), 's1_hi': r(s.s1_hi),
                         'err_share': r(s.error_share), 'mean_d': r(s.mean_d, 2), 'p_n': int(len(gg)), 'p_wins': int(gg.y2.sum()), 'p_mean': r(gg.p.mean()) if len(gg) else None})
        clusters['stats'][season][kname] = rows

# ------------------------------------------------------------------ calibration (frozen model; out-of-fold for ShuttleSet)
reliab = {}
for season, d in SEASONS.items():
    s = d[d.y2.notna() & d.p.notna()]
    q = pd.qcut(s.p, 10, duplicates='drop')
    t = s.assign(q=q).groupby('q', observed=True).agg(n=('y2', 'size'), k=('y2', 'sum'), p=('p', 'mean'))
    reliab[season] = [[r(a), int(b), int(c)] for a, b, c in zip(t.p, t.k, t.n)]          # mean predicted, wins, n
    reliab[season + '_n'] = int(len(s))

# ------------------------------------------------------------------ example smashes for the reach view
ex = []
for season, d in SEASONS.items():
    s = d[d.y2.notna() & d.p.notna() & ~d.flagged & np.isfinite(d[['opp_x_m', 'opp_y_m', 'hit_x_m', 'hit_y_m', 'land_x_m', 'land_y_m', 'shooter_x_m', 'shooter_y_m', 'd_m']]).all(axis=1)]
    pick = list(rng.choice(s[s.y2 == 1].index, 70, replace=False)) + list(rng.choice(s[s.y2 == 0].index, 70, replace=False))
    for i in pick:
        x = s.loc[i]
        ex.append({'season': season, 'kind': 'wrist' if x.smash_kind == 'wrist smash' else 'smash', 'sx': r(x.shooter_x_m, 2), 'sy': r(x.shooter_y_m, 2), 'hx': r(x.hit_x_m, 2), 'hy': r(x.hit_y_m, 2),
                   'lx': r(x.land_x_m, 2), 'ly': r(x.land_y_m, 2), 'ox': r(x.opp_x_m, 2), 'oy': r(x.opp_y_m, 2), 'd': r(x.d_m, 2), 'home': r(x.opp_home_m, 2), 'run': r(x.hit_to_opp_m, 2),
                   'win': int(x.y2), 's1': None if pd.isna(x.y1) else int(x.y1), 'p': r(x.p, 3), 'cluster': x.cluster})
ex = [ex[i] for i in rng.permutation(len(ex))]

# ------------------------------------------------------------------ headline facts
drift = pd.read_csv(REPO / 'modeling' / 'results' / 'test' / 'test_drift.csv')
off = pd.read_csv(REPO / 'modeling' / 'results' / 'test' / 'test_metrics.csv').set_index('model')
facts = {'train': {'n': int(drift.n[0]), 'wins': int(drift.wins[0]), 'rate': r(drift.rate[0]), 'll': r(drift.log_loss[0]), 'auc': r(drift.auc[0]), 'slope': r(drift.cal_slope[0], 3), 'ece': r(drift.ece[0])},
         'test': {'n': int(drift.n[1]), 'wins': int(drift.wins[1]), 'rate': r(drift.rate[1]), 'll': r(drift.log_loss[1]), 'auc': r(drift.auc[1]), 'slope': r(drift.cal_slope[1], 3), 'ece': r(drift.ece[1])},
         'test_auc_ci': [r(off.loc['M1 (frozen model)', 'auc_lo']), r(off.loc['M1 (frozen model)', 'auc_hi'])], 'test_ll_ci': [r(off.loc['M1 (frozen model)', 'log_loss_lo']), r(off.loc['M1 (frozen model)', 'log_loss_hi'])],
         'matches': {'train': int(tr_all.video.nunique()), 'test': int(te_all.video.nunique())}, 'flagged': int(te_all.flagged.sum())}

# ------------------------------------------------------------------ every model result on the test set (frozen model; official numbers re-checked inside)
import test_tables  # noqa: E402
results = test_tables.compute()
print('test-set results computed:', len(results['models']), 'models,', sum(len(v) for v in results['subgroups'].values()), 'subgroup rows,', len(results['matches']), 'matches')

# ------------------------------------------------------------------ all cluster findings (read from modeling/results/clusters/, produced by run_clusters.py)
CL = REPO / 'modeling' / 'results' / 'clusters'


def table(name):
    d = pd.read_csv(CL / name)
    return json.loads(d.replace({np.nan: None}).to_json(orient='records'))


findings = {'evaluation': table('cluster_evaluation_summary.csv'), 'stability': table('zone_pair_stability.csv'), 'groups': table('direction_and_depth_groups.csv'),
            'kmeans_train': table('kmeans_clusters_shuttleset.csv'), 'kmeans_test': table('kmeans_clusters_shuttleset22.csv'), 'hdbscan': table('hdbscan_attempts.csv'), 'kmeans_selection': table('kmeans_selection.csv')}

# ------------------------------------------------------------------ the smash simulator: model probabilities for hypothetical smashes, plus movement and flight speeds from the data
ORIGINS = {3: 'rear-left', 9: 'rear-centre', 4: 'rear-right', 5: 'mid-left', 8: 'mid-centre', 6: 'mid-right'}
LXS, LYS = [0.7, 1.5, 2.3, 3.05, 3.8, 4.6, 5.4], [9.5, 10.7, 12.0]
GXS, GYS = [round(0.3 + 0.5 * i, 2) for i in range(12)], [round(7.2 + 0.5 * j, 2) for j in range(12)]
HOME = (3.05, 6.7 + 3.35)
sim = {'origins': [], 'lx': LXS, 'ly': LYS, 'gx': GXS, 'gy': GYS, 'prob': {}, 'speed': {}}
OX, OY = np.repeat(GXS, len(GYS)), np.tile(GYS, len(GXS))
for oz, on in ORIGINS.items():
    g = tr_use[tr_use.hit_area == oz]
    sim['origins'].append({'zone': on, 'hx': r(g.hit_x_m.median(), 2), 'hy': r(g.hit_y_m.median(), 2), 'sx': r(g.shooter_x_m.median(), 2), 'sy': r(g.shooter_y_m.median(), 2), 'n': int(len(g))})
for ki, kind in enumerate(FM.KINDS):
    sub = tr_use[tr_use.smash_kind == kind]
    med = sub[bundle['numeric']].median()
    modes = {c: sub[c].mode().iloc[0] for c in bundle['categorical']}
    frames, keys = [], []
    for oi, o in enumerate(sim['origins']):
        for xi, lx in enumerate(LXS):
            for yi, ly in enumerate(LYS):
                h2o = np.hypot(OX - o['hx'], OY - o['hy'])
                dline = np.abs((lx - o['hx']) * (o['hy'] - OY) - (o['hx'] - OX) * (ly - o['hy'])) / np.hypot(lx - o['hx'], ly - o['hy'])
                fr = pd.DataFrame(np.tile(med.values, (len(OX), 1)), columns=bundle['numeric'])
                fr['wrist'] = ki
                fr['opp_x_m'], fr['opp_y_m'] = OX, OY
                fr['hit_x_m'], fr['hit_y_m'], fr['shooter_x_m'], fr['shooter_y_m'] = o['hx'], o['hy'], o['sx'], o['sy']
                fr['shooter_hit_dx'], fr['shooter_hit_dy'] = o['hx'] - o['sx'], o['hy'] - o['sy']
                fr['opp_home_m'], fr['hit_to_opp_m'], fr['t_hat_s'] = np.hypot(OX - HOME[0], OY - HOME[1]), h2o, h2o / F.V_MED
                fr['d_m'], fr['d_over_15'], fr['d_over_25'] = dline, np.clip(dline - 1.5, 0, None), np.clip(dline - 2.5, 0, None)
                fr['flight_angle'] = np.degrees(np.arctan2(lx - o['hx'], ly - o['hy']))
                for c, v in modes.items():
                    fr[c] = v
                frames.append(fr)
                keys.append(f'{ki}|{oi}|{xi}|{yi}')
    big = pd.concat(frames, ignore_index=True)
    pp = bundle['models'][kind].predict_proba(big[bundle['numeric'] + bundle['categorical']])[:, 1]
    for i, k in enumerate(keys):
        sim['prob'][k] = np.round(pp[i * len(OX):(i + 1) * len(OX)] * 1000).astype(int).tolist()
    ret = tr_all[(tr_all.smash_kind == kind) & (tr_all.smash_result == 'returned')]
    sim['speed'][str(ki)] = {'shuttle_median': r(ret.v_obs_mps.median(), 1), 'shuttle_p25': r(ret.v_obs_mps.quantile(.25), 1), 'shuttle_p75': r(ret.v_obs_mps.quantile(.75), 1)}

# how fast do opponents actually move? (distance from where they stood at the smash to where they met it, over the flight time)
stk = pd.read_csv(REPO / 'data' / 'clean' / 'strokes_clean.csv')
stk = stk[~stk.is_placeholder].sort_values(['rally_id', 'ball_round'])
stk['nx'], stk['ny'] = 6.1 - stk.groupby('rally_id').hit_x_m.shift(-1), 13.4 - stk.groupby('rally_id').hit_y_m.shift(-1)   # the next stroke is stored in its own shooter's frame (rotated 180 degrees): flip it back
mv = tr_all.merge(stk[['rally_id', 'ball_round', 'nx', 'ny']], on=['rally_id', 'ball_round'], how='left')
mv = mv[(mv.smash_result == 'returned') & np.isfinite(mv.nx) & np.isfinite(mv.opp_x_m) & (mv.t_obs_s > 0.25)]
speed = np.hypot(mv.nx - mv.opp_x_m, mv.ny - mv.opp_y_m) / mv.t_obs_s
sim['opp_speed'] = {'median': r(speed.median(), 1), 'p75': r(speed.quantile(.75), 1), 'p90': r(speed.quantile(.9), 1), 'n': int(len(speed))}
import reach_check  # noqa: E402
best = reach_check.choose(tr_all)
sim['reach_check'] = {'vo': best['vo'], 'reach': best['reach'], 'train': best, 'test': reach_check.evaluate(te_all[~te_all.flagged], best['vo'], best['reach']), 'test_default_alt': reach_check.evaluate(te_all[~te_all.flagged], sim['opp_speed']['p75'], 0.5)}
print('reach check chosen on ShuttleSet:', {k: round(v, 3) for k, v in best.items()}, '| on ShuttleSet22:', {k: round(v, 3) for k, v in sim['reach_check']['test'].items()})
print('simulator grids:', len(sim['prob']), 'scenarios; shuttle speed', sim['speed'], '; opponent average speed (m/s)', sim['opp_speed'])

DATA = {'cell': CELL, 'nx': NX, 'ny': NY, 'y0': Y0, 'dEdges': D_EDGES, 'grid': grid, 'dcurve': dcurve, 'clusters': clusters, 'reliab': reliab, 'examples': ex, 'facts': facts, 'minCount': C.MIN_COUNT, 'thin': C.THIN,
        'results': results, 'findings': findings, 'sim': sim}
out = HERE / 'data' / 'shotscope_data.js'
out.write_text('window.SS_DATA = ' + json.dumps(DATA, separators=(',', ':')) + ';\n', encoding='utf-8')
print(f'wrote {out.relative_to(REPO)} ({out.stat().st_size / 1e3:.0f} KB; {len(ex)} example smashes; {len(clusters["meta"])} clusters)')
