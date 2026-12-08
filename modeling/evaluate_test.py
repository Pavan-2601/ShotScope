"""One-shot evaluation of the frozen ShotScope model on the held-out ShuttleSet22 matches.

    python modeling/evaluate_test.py            # the real run: writes modeling/results/test/ and refuses to run a second time
    python modeling/evaluate_test.py --smoke    # exercises the same code on the TRAINING data (output in results/test_smoke/)

Rules followed here:
  * the model and its settings are frozen (modeling/models/); nothing is tuned or refitted on ShuttleSet22
  * smash and wrist smash are modelled separately (one model per kind)
  * all labelled test smashes are kept, except those involving WANG Zhi Yi (no height on record);
    rallies with bad court geometry or missing reach inputs are FLAGGED and kept, and results are shown with and without them
  * intervals come from resampling whole matches
Comparison models (M0, M2, B1, B2) use the same settings and are trained on ShuttleSet only; M1 is the frozen model.
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features as F  # noqa: E402
import final_model as FM  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score  # noqa: E402

REPO = HERE.parent
TARGET = FM.TARGET
N_BOOT, N_BOOT_AUC, SEED = 1000, 400, 2026
EXCLUDED_PLAYER = 'WANG Zhi Yi'


# ------------------------------------------------------------------ metrics
def point_loss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def ece_score(y, p, bins=10):
    q = pd.qcut(p, bins, duplicates='drop')
    t = pd.DataFrame({'y': y, 'p': p, 'q': q}).groupby('q', observed=True).agg(n=('y', 'size'), y=('y', 'mean'), p=('p', 'mean'))
    return float((t.n * (t.y - t.p).abs()).sum() / t.n.sum())


def calibration_line(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    z = np.log(p / (1 - p)).reshape(-1, 1)
    m = LogisticRegression(C=1e6, max_iter=2000).fit(z, y)
    return float(m.intercept_[0]), float(m.coef_[0, 0])


def metrics(y, p):
    out = dict(n=len(y), wins=int(y.sum()), rate=float(y.mean()), log_loss=float(log_loss(y, p, labels=[0, 1])), brier=float(brier_score_loss(y, p)))
    ok = len(np.unique(y)) == 2 and len(y) >= 30
    out['auc'] = float(roc_auc_score(y, p)) if ok else np.nan
    out['pr_auc'] = float(average_precision_score(y, p)) if ok else np.nan
    if ok:
        out['ece'] = ece_score(y, p)
        out['cal_intercept'], out['cal_slope'] = calibration_line(y, p)
    return out


class Boot:
    """Match-level bootstrap: whole matches are resampled."""

    def __init__(self, videos):
        codes, names = pd.factorize(videos)
        self.codes, self.nm = codes, len(names)
        self.rows = [np.where(codes == m)[0] for m in range(self.nm)]
        self.n_per = np.bincount(codes, minlength=self.nm)
        rng = np.random.default_rng(SEED)
        self.draws = [rng.integers(0, self.nm, self.nm) for _ in range(N_BOOT)]
        self.draw_rows = [np.concatenate([self.rows[m] for m in b]) for b in self.draws[:N_BOOT_AUC]]

    def mean(self, values):
        s = np.bincount(self.codes, weights=values, minlength=self.nm)
        return np.array([s[b].sum() / self.n_per[b].sum() for b in self.draws])

    def ci(self, values):
        return tuple(np.percentile(self.mean(values), [2.5, 97.5]))

    def auc_ci(self, y, p):
        a = []
        for r in self.draw_rows:
            if len(np.unique(y[r])) == 2:
                a.append(roc_auc_score(y[r], p[r]))
        return tuple(np.percentile(a, [2.5, 97.5]))


# ------------------------------------------------------------------ feature sets and models
def candidate_sets():
    ctx_num, ctx_cat = F.GROUPS['context']
    return {'M0 hit-time only': F.columns_of('M0 hit-time only'), 'M1 (frozen model)': F.columns_of(FM.FEATURE_SET),
            'M2 + landing features (upper bound)': F.columns_of('M2 + landing-point features'),
            'B1 landing zone only': ([], ['zone_group']), 'B2 zone + coordinates + context': (ctx_num + ['land_x_m', 'land_y_m'], ['zone_group'] + ctx_cat)}


def predict_sets(tr, te, bundle):
    """Test-set probabilities from every candidate, one model per smash kind, all trained on ShuttleSet only."""
    sets = candidate_sets()
    P = {name: pd.Series(np.nan, index=te.index) for name in sets}
    P['no features (training rate of that kind)'] = pd.Series(np.nan, index=te.index)
    for kind in FM.KINDS:
        sub, mt = tr[tr.smash_kind == kind], te.smash_kind == kind
        ysub = sub[TARGET].astype(int).values
        for name, (num, cat) in sets.items():
            if name.startswith('M1'):
                P[name][mt] = bundle['models'][kind].predict_proba(te.loc[mt, num + cat])[:, 1]
            else:
                P[name][mt] = FM.make_model(num, cat).fit(sub[num + cat], ysub).predict_proba(te.loc[mt, num + cat])[:, 1]
        P['no features (training rate of that kind)'][mt] = ysub.mean()
    return P


def train_cv_reference(tr, repeats=2, k=10):
    """Out-of-fold predictions of the frozen recipe on the training matches (for the drift comparison)."""
    num, cat = F.columns_of(FM.FEATURE_SET)
    p = np.zeros((repeats, len(tr)))
    for r in range(repeats):
        rng = np.random.default_rng(100 + r)
        vids = np.unique(tr.video.values)
        rng.shuffle(vids)
        fold_of = {v: i % k for i, v in enumerate(vids)}
        f = np.array([fold_of[v] for v in tr.video.values])
        for i in range(k):
            te_i = f == i
            for kind in FM.KINDS:
                a, b = (~te_i) & (tr.smash_kind.values == kind), te_i & (tr.smash_kind.values == kind)
                if b.any():
                    m = FM.make_model(num, cat).fit(tr.loc[a, num + cat], tr.loc[a, TARGET].astype(int).values)
                    p[r, b] = m.predict_proba(tr.loc[b, num + cat])[:, 1]
    return p.mean(axis=0)


# ------------------------------------------------------------------ main
def prepare_test(smoke=False):
    """The evaluation strokes: all labelled test smashes except those involving the excluded player, with the geometry flag and the
    seen-in-ShuttleSet flag. Returns (all strokes, evaluation strokes, funnel table). Reads ShuttleSet22 unless smoke=True."""
    if smoke:
        te_all = F.build_frame('train')
        te_all['_seen'] = np.random.default_rng(1).random(len(te_all)) < 0.5
    else:
        te_all = F.build_frame('test')
        cw = pd.read_csv(REPO / 'data' / 'clean_shuttleset22' / 'player_crosswalk.csv').set_index('player_name_shuttleset22')
        te_all['_seen'] = te_all.player_name.map(cw.seen_in_shuttleset).fillna(False).astype(bool)
    steps = [('smash-type strokes in the data', len(te_all))]
    te = te_all[te_all[TARGET].notna() & te_all.smash_kind.isin(FM.KINDS)]
    steps.append(('with an S2 label (returned or won directly)', len(te)))
    involves = (te.player_name == EXCLUDED_PLAYER) | (te.opponent_name == EXCLUDED_PLAYER)
    steps.append((f'after removing smashes involving {EXCLUDED_PLAYER} (no height on record)', len(te) - int(involves.sum())))
    te = te[~involves].reset_index(drop=True)
    te['flagged'] = ~te.geometry_ok.astype(bool) | ~te.has_reach_inputs.astype(bool)
    return te_all, te, pd.DataFrame(steps, columns=['step', 'strokes'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--smoke', action='store_true', help='run the same code on the training data (no ShuttleSet22)')
    ap.add_argument('--force', action='store_true', help='allow a second real run (do not use it to tune anything)')
    a = ap.parse_args()
    out_dir = HERE / 'results' / ('test_smoke' if a.smoke else 'test')
    lock = out_dir / 'test_metrics.csv'
    if not a.smoke and lock.exists() and not a.force:
        sys.exit(f'{lock} exists: the test set has already been scored. Refusing to run again (the point is a single look).')
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    bundle = FM.load()
    man = bundle['manifest']
    for f, h in man['training_data_sha256'].items():
        assert FM._sha256(REPO / 'data' / 'clean' / f) == h, f'training data changed since the model was frozen ({f})'
    tr = FM.training_frame()

    te_all, te, steps_df = prepare_test(smoke=a.smoke)
    print(steps_df.to_string(index=False))
    print(f'kept and flagged (bad geometry or missing reach inputs): {int(te.flagged.sum())} strokes in {te[te.flagged].video.nunique()} matches')

    P = predict_sets(tr, te, bundle)
    main_name = 'M1 (frozen model)'
    p_main = P[main_name].values
    assert np.isfinite(p_main).all(), 'the frozen model returned NaN for some test strokes'
    boot = Boot(te.video.values)

    # ---- overall results for every candidate
    rows = []
    for name, p in P.items():
        p = p.values
        m = metrics(y, p)
        m['log_loss_lo'], m['log_loss_hi'] = boot.ci(point_loss(y, p))
        m['brier_lo'], m['brier_hi'] = boot.ci((y - p) ** 2)
        if np.std(p) > 1e-9:
            m['auc_lo'], m['auc_hi'] = boot.auc_ci(y, p)
        rows.append({'model': name, **m})
    overall = pd.DataFrame(rows)

    # ---- paired comparisons (log loss; negative = first model better)
    L = {k: point_loss(y, v.values) for k, v in P.items()}
    base = 'no features (training rate of that kind)'
    pairs = [(main_name, base), (main_name, 'M0 hit-time only'), (main_name, 'B1 landing zone only'), (main_name, 'B2 zone + coordinates + context'),
             ('M2 + landing features (upper bound)', main_name)]
    comp = []
    for A, B in pairs:
        d = L[A] - L[B]
        lo, hi = boot.ci(d)
        comp.append({'first': A, 'second': B, 'delta_log_loss': float(d.mean()), 'lo': lo, 'hi': hi, 'clear': bool(hi < 0 or lo > 0)})
    comp = pd.DataFrame(comp)

    # ---- subgroups for the frozen model (each with its own match-bootstrap interval)
    te['p'] = p_main
    te['y'] = y
    groups = {'all test smashes (flagged kept)': np.ones(len(te), bool), 'unflagged only': ~te.flagged.values, 'flagged only': te.flagged.values,
              'smash': (te.smash_kind == 'smash').values, 'wrist smash': (te.smash_kind == 'wrist smash').values,
              'men': (te.gender == 'men').values, 'women': (te.gender == 'women').values,
              'shooter seen in ShuttleSet': te._seen.values, 'shooter not in ShuttleSet': ~te._seen.values}
    sub_rows = []
    for g, mask in groups.items():
        if mask.sum() < 10:
            continue
        m = metrics(y[mask], p_main[mask])
        sb = Boot(te.video.values[mask]) if mask.sum() > 30 else None
        if sb is not None:
            m['log_loss_lo'], m['log_loss_hi'] = sb.ci(point_loss(y[mask], p_main[mask]))
            if m.get('auc') == m.get('auc'):
                try:
                    m['auc_lo'], m['auc_hi'] = sb.auc_ci(y[mask], p_main[mask])
                except Exception:
                    pass
        m['no_feature_log_loss'] = float(L[base][mask].mean())
        sub_rows.append({'group': g, **m})
    sub = pd.DataFrame(sub_rows)

    # ---- drift: the same recipe in cross-validation on ShuttleSet (training matches)
    p_cv = train_cv_reference(tr)
    ytr = tr[TARGET].astype(int).values
    ref = metrics(ytr, p_cv)
    drift = pd.DataFrame([{'data': 'ShuttleSet (10-fold cross-validation by match)', **ref}, {'data': 'ShuttleSet22 (held-out test)', **metrics(y, p_main)}])
    print(drift[['data', 'n', 'rate', 'log_loss', 'brier', 'auc', 'ece', 'cal_slope']].round(3).to_string(index=False))

    # ---- write results
    overall.to_csv(out_dir / 'test_metrics.csv', index=False)
    comp.to_csv(out_dir / 'test_comparisons.csv', index=False)
    sub.to_csv(out_dir / 'test_subgroups.csv', index=False)
    drift.to_csv(out_dir / 'test_drift.csv', index=False)
    steps_df.to_csv(out_dir / 'test_set_funnel.csv', index=False)
    te[['match_uid', 'rally_id', 'ball_round', 'smash_kind', 'gender', 'flagged', '_seen', 'y', 'p']].rename(columns={'_seen': 'shooter_seen'}) \
        .to_csv(out_dir / 'test_predictions.csv', index=False)
    (out_dir / 'run_info.json').write_text(json.dumps({'run_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'smoke': a.smoke, 'model_manifest': man['created'],
                                                      'n_test_matches': int(te.video.nunique()), 'n_boot': N_BOOT, 'seconds': round(time.time() - t0)}, indent=2))
    figure(overall, sub, te, p_cv, ytr, out_dir)
    report(overall, comp, sub, drift, steps_df, te, out_dir, a.smoke)
    print(f'\nwritten to {out_dir}  ({time.time() - t0:.0f} s)')


# ------------------------------------------------------------------ figure and report
def figure(overall, sub, te, p_cv, ytr, out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    BLUE, ORANGE, MUTED, GRID = '#2a78d6', '#eb6834', '#52514e', '#d9d8d3'
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': GRID, 'axes.grid': True, 'grid.color': GRID, 'font.size': 9})
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    for p, yy, c, lab in ((p_cv, ytr, BLUE, 'ShuttleSet (cross-validation)'), (te.p.values, te.y.values, ORANGE, 'ShuttleSet22 (test)')):
        t = pd.DataFrame({'y': yy, 'p': p, 'q': pd.qcut(p, 10, duplicates='drop')}).groupby('q', observed=True).agg(p=('p', 'mean'), y=('y', 'mean'))
        ax[0].plot(t.p, t.y, 'o-', color=c, label=lab)
    ax[0].plot([0, .8], [0, .8], color='k', lw=1)
    ax[0].set(xlabel='predicted probability (decile average)', ylabel='share that won directly', title='Calibration: training vs test')
    ax[0].legend(frameon=False)
    o = overall.iloc[::-1]
    ypos = np.arange(len(o))
    ax[1].hlines(ypos, o.log_loss_lo, o.log_loss_hi, color=MUTED, lw=2)
    ax[1].plot(o.log_loss, ypos, 'o', color=BLUE, ms=7)
    ax[1].set_yticks(ypos)
    ax[1].set_yticklabels(o.model, fontsize=8)
    ax[1].set(xlabel='log loss (lower is better), 95% interval over test matches', title='Test-set log loss by model')
    s = sub.dropna(subset=['auc']).iloc[::-1]
    yy = np.arange(len(s))
    ax[2].plot(s.auc, yy, 'o', color=BLUE, ms=7)
    if 'auc_lo' in s:
        ax[2].hlines(yy, s.auc_lo, s.auc_hi, color=MUTED, lw=2)
    ax[2].set_yticks(yy)
    ax[2].set_yticklabels(s.group, fontsize=8)
    ax[2].set(xlabel='AUC of the frozen model', title='Subgroups')
    plt.tight_layout()
    fig.savefig(out_dir / 'test_results.png', dpi=130)
    plt.close(fig)


def md_table(df):
    cols = list(df.columns)
    rows = ['| ' + ' | '.join(str(c) for c in cols) + ' |', '|' + '---|' * len(cols)]
    for _, r in df.iterrows():
        rows.append('| ' + ' | '.join('' if (isinstance(v, float) and v != v) else str(v) for v in r.values) + ' |')
    return '\n'.join(rows)


def report(overall, comp, sub, drift, steps, te, out_dir, smoke):
    f = lambda v: f'{v:.3f}'
    m = overall.set_index('model')
    mm, bb = m.loc['M1 (frozen model)'], m.loc['no features (training rate of that kind)']
    L = ['# ShuttleSet22 test results (frozen model, one-shot)' + ('  [SMOKE RUN: training data, not a real result]' if smoke else ''), '',
         f'Frozen model: gradient boosting on feature set M1, one model per smash kind, trained on ShuttleSet only. {te.video.nunique()} test matches, {len(te):,} labelled smashes, {int(te.y.sum())} direct wins ({te.y.mean():.1%}).',
         '', '## Which strokes', '', md_table(steps), '',
         f'Rallies with bad geometry or missing reach inputs are flagged and kept ({int(te.flagged.sum())} strokes); see the subgroup table for results with and without them.', '',
         '## Overall', '',
         f'* log loss **{f(mm.log_loss)}** ({f(mm.log_loss_lo)} to {f(mm.log_loss_hi)}) against {f(bb.log_loss)} for the training win rate of each kind',
         f'* Brier {f(mm.brier)}, ROC AUC **{f(mm.auc)}** ({f(mm.auc_lo)} to {f(mm.auc_hi)}), PR AUC {f(mm.pr_auc)} (base rate {mm.rate:.3f})',
         f'* calibration slope {f(mm.cal_slope)}, intercept {f(mm.cal_intercept)}, ECE {f(mm.ece)}', '',
         md_table(overall.round(3)), '', '## Paired differences in log loss (negative = first model better)', '', md_table(comp.round(4)), '',
         '## Subgroups (frozen model)', '', md_table(sub.round(3)), '', '## Training cross-validation vs test (drift)', '', md_table(drift.round(3)), '',
         '## Notes', '', '* Nothing was tuned or refitted on ShuttleSet22. Differences from the training results are findings, not things to fix.',
         '* M2, B1 and B2 use the recorded landing point and are upper bounds / baselines, not eligible as the main model.',
         f'* Smashes involving {EXCLUDED_PLAYER} are left out because no height is on record.']
    (out_dir / 'TEST_RESULTS.md').write_text('\n'.join(L), encoding='utf-8')


if __name__ == '__main__':
    main()
