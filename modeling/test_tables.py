"""Test-set result tables for the ShotScope interface. Loads the FROZEN model and the official one-shot results; nothing is tuned or refitted
on ShuttleSet22. The comparison models and the ablations are trained on ShuttleSet only, with the frozen settings, one model per smash kind.

    import test_tables; T = test_tables.compute()

compute() asserts that the frozen model and all six candidates reproduce the official test numbers (modeling/results/test/) exactly.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate_test as ET  # noqa: E402
import features as F  # noqa: E402
import final_model as FM  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402

REPO = HERE.parent
RES = HERE / 'results' / 'test'
KEYMAP = {'M0 hit-time only': 'M0', 'M1 (frozen model)': 'M1', 'M2 + landing features (upper bound)': 'M2', 'B1 landing zone only': 'B1',
          'B2 zone + coordinates + context': 'B2', 'no features (training rate of that kind)': 'BASE'}
THR = np.round(np.arange(0, 1.0001, 0.005), 3)
CAL_K = [5, 8, 10, 15, 20]


def rnd(x, n=4):
    return None if x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x)) else round(float(x), n)


def counts_on_grid(yv, p):
    pred = p[None, :] >= THR[:, None]
    tp = (pred & (yv[None, :] == 1)).sum(1)
    fp = (pred & (yv[None, :] == 0)).sum(1)
    return [tp.tolist(), fp.tolist(), (int(yv.sum()) - tp).tolist(), (int((yv == 0).sum()) - fp).tolist()]


def dbin(s):
    return pd.cut(s, [0, 1, 1.5, 2.5, 100], right=False, labels=['d < 1 m', 'd 1 to 1.5 m', 'd 1.5 to 2.5 m', 'd 2.5 m or more']).astype(object).where(s.notna(), 'missing (reach inputs)')


def compute():
    bundle = FM.load()
    for f, h in bundle['manifest']['training_data_sha256'].items():
        assert FM._sha256(REPO / 'data' / 'clean' / f) == h, f'training data changed since the model was frozen ({f})'
    tr = FM.training_frame().reset_index(drop=True)
    te_all, te, funnel = ET.prepare_test()
    y, ytr = te[ET.TARGET].astype(int).values, tr[ET.TARGET].astype(int).values
    P = ET.predict_sets(tr, te, bundle)
    PT = {KEYMAP[k]: v.values for k, v in P.items()}
    official = pd.read_csv(RES / 'test_metrics.csv').set_index('model')
    for name, k in KEYMAP.items():
        assert abs(ET.metrics(y, PT[k])['log_loss'] - official.loc[name, 'log_loss']) < 1e-9, f'{name}: does not match the official result'
    saved = pd.read_csv(RES / 'test_predictions.csv')
    assert len(saved) == len(te) and np.allclose(saved.p.values, PT['M1']), 'frozen-model predictions differ from the official run'
    p_cv = ET.train_cv_reference(tr)
    PT['TRAIN'] = p_cv
    YY = {k: (ytr if k == 'TRAIN' else y) for k in PT}
    boot_te, boot_tr = ET.Boot(te.video.values), ET.Boot(tr.video.values)
    out = {}

    # ---- the test set, and what differs from the training set
    out['funnel'] = [[r.step, int(r.strokes)] for r in funnel.itertuples()]
    out['n_matches'] = int(te.video.nunique())
    out['n_flagged'] = int(te.flagged.sum())

    # ---- model comparison with intervals (official numbers) and the training cross-validation reference
    models = []
    for name, k in KEYMAP.items():
        o = official.loc[name]
        models.append({'key': k, 'name': name, 'll': rnd(o.log_loss), 'll_lo': rnd(o.log_loss_lo), 'll_hi': rnd(o.log_loss_hi), 'auc': rnd(o.auc), 'auc_lo': rnd(o.get('auc_lo')), 'auc_hi': rnd(o.get('auc_hi')),
                       'brier': rnd(o.brier), 'brier_lo': rnd(o.brier_lo), 'brier_hi': rnd(o.brier_hi), 'pr': rnd(o.pr_auc), 'ece': rnd(o.ece), 'slope': rnd(o.cal_slope, 3), 'icpt': rnd(o.cal_intercept, 3)})
    out['models'] = models
    mt = ET.metrics(ytr, p_cv)
    lo, hi = boot_tr.ci(ET.point_loss(ytr, p_cv))
    alo, ahi = boot_tr.auc_ci(ytr, p_cv)
    blo, bhi = boot_tr.ci((ytr - p_cv) ** 2)
    out['train'] = {'ll': rnd(mt['log_loss']), 'll_lo': rnd(lo), 'll_hi': rnd(hi), 'auc': rnd(mt['auc']), 'auc_lo': rnd(alo), 'auc_hi': rnd(ahi), 'brier': rnd(mt['brier']), 'brier_lo': rnd(blo), 'brier_hi': rnd(bhi),
                    'pr': rnd(mt['pr_auc']), 'ece': rnd(mt['ece']), 'slope': rnd(mt['cal_slope'], 3), 'icpt': rnd(mt['cal_intercept'], 3), 'rate': rnd(ytr.mean(), 6), 'n': int(len(ytr)), 'wins': int(ytr.sum())}
    out['test_rate'] = rnd(y.mean(), 6)
    out['test_n'] = int(len(y))
    out['test_wins'] = int(y.sum())
    comp = pd.read_csv(RES / 'test_comparisons.csv')
    out['comparisons'] = [{'first': r['first'], 'second': r['second'], 'delta': rnd(r.delta_log_loss), 'lo': rnd(r.lo), 'hi': rnd(r.hi), 'clear': bool(r.clear)} for _, r in comp.iterrows()]

    # ---- curves, bins, lift
    out['thr'] = THR.tolist()
    out['grid'] = {k: counts_on_grid(YY[k], PT[k]) for k in PT if k != 'BASE'}
    out['cal'] = {}
    out['lift'] = {}
    for k in PT:
        if k == 'BASE':
            continue
        out['cal'][k] = {}
        for kk in CAL_K:
            t = pd.DataFrame({'y': YY[k], 'p': PT[k], 'q': pd.qcut(PT[k], kk, duplicates='drop')}).groupby('q', observed=True).agg(n=('y', 'size'), y=('y', 'mean'), p=('p', 'mean'), k=('y', 'sum'))
            out['cal'][k][str(kk)] = [[rnd(a), rnd(b), int(n), int(w)] for a, b, n, w in zip(t.p, t.y, t.n, t.k)]
        dec = pd.qcut(pd.Series(PT[k]).rank(method='first'), 10, labels=False)
        t = pd.DataFrame({'y': YY[k], 'p': PT[k], 'd': dec}).groupby('d').agg(n=('y', 'size'), wins=('y', 'sum'), pm=('p', 'mean'))
        out['lift'][k] = [[int(n), int(w), rnd(pm)] for n, w, pm in zip(t.n, t.wins, t.pm)]

    # ---- subgroups of the frozen model (with training cross-validation values where the grouping exists)
    TE_G = {'Gender': te.gender.values, 'Smash kind': te.smash_kind.values, 'Shooter in ShuttleSet?': np.where(te._seen, 'shooter seen in ShuttleSet', 'shooter not in ShuttleSet'),
            'Court geometry': np.where(te.flagged, 'flagged (bad geometry or missing reach inputs)', 'unflagged'), 'Previous stroke': te.prev_group.values, 'Reach (d)': dbin(te.d_m).values,
            'Tournament': te.tournament.str.replace(r'\s+(BWF )?World Tour.*', '', regex=True).str.slice(0, 34).values}
    TR_G = {'Gender': tr.gender.values, 'Smash kind': tr.smash_kind.values, 'Previous stroke': tr.prev_group.values, 'Reach (d)': dbin(tr.d_m).values}

    def stats_for(mask, yy, pp, vids):
        m = ET.metrics(yy[mask], pp[mask])
        o = {'n': int(mask.sum()), 'wins': int(yy[mask].sum()), 'rate': rnd(yy[mask].mean()), 'pm': rnd(pp[mask].mean()), 'auc': rnd(m.get('auc')), 'll': rnd(m['log_loss']), 'slope': rnd(m.get('cal_slope'), 3)}
        if mask.sum() >= 30 and len(np.unique(vids[mask])) >= 3:
            b = ET.Boot(vids[mask])
            o['ll_lo'], o['ll_hi'] = [rnd(v) for v in b.ci(ET.point_loss(yy[mask], pp[mask]))]
            try:
                o['auc_lo'], o['auc_hi'] = [rnd(v) for v in b.auc_ci(yy[mask], pp[mask])]
            except Exception:
                pass
        return o

    out['subgroups'] = {}
    for gname, arr in TE_G.items():
        rows = []
        for lab in pd.unique(arr):
            mask = arr == lab
            if mask.sum() < 10:
                continue
            r = {'label': str(lab), **stats_for(mask, y, PT['M1'], te.video.values)}
            if gname in TR_G and (TR_G[gname] == lab).sum() >= 10:
                r['train'] = stats_for(TR_G[gname] == lab, ytr, p_cv, tr.video.values)
            rows.append(r)
        out['subgroups'][gname] = sorted(rows, key=lambda r: -r['n'])

    # ---- match by match
    matches = []
    for vid, g in te.assign(p=PT['M1'], y=y).groupby('video'):
        mm = ET.metrics(g.y.values, g.p.values)
        matches.append({'name': vid.replace('_', ' ')[:64], 'gender': g.gender.iloc[0], 'n': int(len(g)), 'wins': int(g.y.sum()), 'rate': rnd(g.y.mean()), 'pm': rnd(g.p.mean()), 'auc': rnd(mm.get('auc')), 'll': rnd(mm['log_loss']), 'flagged': int(g.flagged.sum())})
    out['matches'] = matches

    # ---- do the findings hold? ablations and the research-question comparisons, on training cross-validation and on the test set
    M1_GROUPS = list(F.FEATURE_SETS[FM.FEATURE_SET])
    D_COLS = ['d_m', 'd_over_15', 'd_over_25']

    def cols_without(groups_to_drop=(), cols_to_drop=()):
        num, cat = [], []
        for g in M1_GROUPS:
            if g in groups_to_drop:
                continue
            num += F.GROUPS[g][0]
            cat += F.GROUPS[g][1]
        return [c for c in dict.fromkeys(num) if c not in cols_to_drop], [c for c in dict.fromkeys(cat) if c not in cols_to_drop]

    VARS = {'full M1': cols_without()}
    for g in M1_GROUPS:
        VARS[f'drop {g}'] = cols_without(groups_to_drop=(g,))
    VARS['drop only the heights'] = cols_without(cols_to_drop=('shooter_height', 'opp_height', 'height_diff'))
    VARS['drop only handedness'] = cols_without(cols_to_drop=('shooter_left', 'opp_left'))
    VARS['drop only gender'] = cols_without(cols_to_drop=('women',))
    VARS['drop only t_since_prev_s'] = cols_without(cols_to_drop=('t_since_prev_s',))
    num0, cat0 = F.columns_of('M0 hit-time only')
    VARS['positions and context only (M0)'] = (num0, cat0)
    VARS['M0 + d only'] = (num0 + D_COLS, cat0)
    VARS['M0 + flight angle only'] = (num0 + ['flight_angle'], cat0)
    VARS['M0 + d + flight angle (M1)'] = cols_without()
    VARS['M1 without d'] = cols_without(cols_to_drop=tuple(D_COLS))
    bn, bc = cols_without(cols_to_drop=tuple(F.GROUPS['static attributes'][0]))
    VARS['no player attributes'] = (bn, bc)
    VARS['all attributes (M1)'] = cols_without()
    VARS['+ heights only'] = (bn + ['shooter_height', 'opp_height', 'height_diff'], bc)
    VARS['+ opponent height only'] = (bn + ['opp_height'], bc)
    VARS['+ shooter height only'] = (bn + ['shooter_height'], bc)
    VARS['+ handedness only'] = (bn + ['shooter_left', 'opp_left'], bc)
    VARS['+ gender only'] = (bn + ['women'], bc)
    uniq = {}
    for n_, (a, b) in VARS.items():
        uniq.setdefault((tuple(sorted(a)), tuple(sorted(b))), (list(a), list(b)))

    def fit_test(num, cat):
        o = np.full(len(te), np.nan)
        for kind in FM.KINDS:
            a, b = (tr.smash_kind == kind).values, (te.smash_kind == kind).values
            o[b] = FM.make_model(num, cat).fit(tr.loc[a, num + cat], ytr[a]).predict_proba(te.loc[b, num + cat])[:, 1]
        return o

    def cv_train(num, cat, k=10):
        rng = np.random.default_rng(100)
        vids = np.unique(tr.video.values)
        rng.shuffle(vids)
        fold_of = {v: i % k for i, v in enumerate(vids)}
        f = np.array([fold_of[v] for v in tr.video.values])
        o = np.zeros(len(tr))
        for i in range(k):
            for kind in FM.KINDS:
                a, b = (f != i) & (tr.smash_kind.values == kind), (f == i) & (tr.smash_kind.values == kind)
                if b.any():
                    o[b] = FM.make_model(num, cat).fit(tr.loc[a, num + cat], ytr[a]).predict_proba(tr.loc[b, num + cat])[:, 1]
        return o

    keys = list(uniq)
    res_ = Parallel(n_jobs=6)(delayed(lambda n_, c_: (fit_test(n_, c_), cv_train(n_, c_)))(*uniq[k]) for k in keys)
    LOSS = {k: (ET.point_loss(y, a), ET.point_loss(ytr, b)) for k, (a, b) in zip(keys, res_)}

    def loss_of(name):
        n_, c_ = VARS[name]
        return LOSS[(tuple(sorted(n_)), tuple(sorted(c_)))]

    def delta_row(label, var, ref):
        lt, lr = loss_of(var), loss_of(ref)
        o = {'label': label}
        for tag, i, bt in (('test', 0, boot_te), ('train', 1, boot_tr)):
            d = lt[i] - lr[i]
            lo_, hi_ = bt.ci(d)
            o[tag] = {'delta': rnd(d.mean()), 'lo': rnd(lo_), 'hi': rnd(hi_)}
        return o

    out['findings'] = {'abl': [delta_row(n, n, 'full M1') for n in VARS if n.startswith('drop')],
                       'rq1': [delta_row(n, n, 'positions and context only (M0)') for n in ('M0 + d only', 'M0 + flight angle only', 'M0 + d + flight angle (M1)')]
                              + [delta_row('d given the flight angle (remove d from M1)', 'M1 without d', 'full M1')],
                       'rq2': [delta_row(n, n, 'no player attributes') for n in ('all attributes (M1)', '+ heights only', '+ opponent height only', '+ shooter height only', '+ handedness only', '+ gender only')]}
    return out
