"""How much do the landing-point features improve the model?  Run:  python modeling/compare_landing_features.py

Three feature sets (see features.py): M0 hit-time only, M1 main (+ flight direction and d), M2 (+ landing-point features).
Each is scored with logistic regression and gradient boosting, for S2 (won the point directly) and S1 (shooter won the rally).
TRAINING data only (ShuttleSet). The ShuttleSet22 test set is not used.

Scoring: 10-fold cross-validation in which whole matches are held out, repeated REPEATS times with different match-to-fold
assignments; predictions are averaged over the repeats. Uncertainty: 1,000 resamples of whole matches.
Writes modeling/results/{landing_comparison.csv, landing_differences.csv, landing_comparison.png}.
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import features as F

warnings.filterwarnings('ignore')
OUT = Path(__file__).resolve().parent / 'results'
K, REPEATS, BOOT = 10, 5, 1000
TARGETS = {'S2': 'S2_won_directly', 'S1': 'S1_rally_won'}
ALGOS = ('logistic', 'boosting')
COLORS = {'M0 hit-time only': '#52514e', 'M1 main (+ direction and d)': '#2a78d6', 'M2 + landing-point features': '#eb6834'}
INK, MUTED, SURF, GRID = '#0b0b0b', '#52514e', '#fcfcfb', '#d9d8d3'


def make_model(algo, num, cat):
    pre = ColumnTransformer([('n', StandardScaler(), num)] + ([('c', OneHotEncoder(handle_unknown='ignore'), cat)] if cat else []))
    if algo == 'logistic':
        return make_pipeline(pre, LogisticRegression(C=0.3, max_iter=3000))
    return make_pipeline(pre, HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, l2_regularization=2.0,
                                                             min_samples_leaf=30, random_state=0))


def grouped_folds(groups, seed):
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    rng.shuffle(uniq)
    fold_of = {g: i % K for i, g in enumerate(uniq)}
    f = np.array([fold_of[g] for g in groups])
    return [(np.where(f != i)[0], np.where(f == i)[0]) for i in range(K)]


def ece(y, p, bins=10):
    q = pd.qcut(p, bins, duplicates='drop')
    g = pd.DataFrame({'y': y, 'p': p, 'q': q}).groupby('q', observed=True).agg(n=('y', 'size'), y=('y', 'mean'), p=('p', 'mean'))
    return float((g.n * (g.y - g.p).abs()).sum() / g.n.sum())


def point_loss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frame = F.build_frame()
    rows, diffs, preds_store = [], [], {}
    rng = np.random.default_rng(0)
    for tname, tcol in TARGETS.items():
        d = F.usable(frame, tcol)
        y = d[tcol].astype(int).values
        groups = d.video.values
        codes = pd.factorize(groups)[0]
        nm = codes.max() + 1
        n_per = np.bincount(codes, minlength=nm)
        print(f'\n=== {tname}: {len(d)} smash-type strokes, {y.sum()} positives ({y.mean():.1%}), {nm} matches ===')
        boot_idx = [rng.integers(0, nm, nm) for _ in range(BOOT)]
        loss = {}
        for algo in ALGOS:
            for sname in F.FEATURE_SETS:
                num, cat = F.columns_of(sname)
                reps = []
                for r in range(REPEATS):
                    p = np.zeros(len(d))
                    for tr, te in grouped_folds(groups, 100 + r):
                        p[te] = make_model(algo, num, cat).fit(d.iloc[tr], y[tr]).predict_proba(d.iloc[te])[:, 1]
                    reps.append(p)
                p = np.mean(reps, axis=0)
                pl = point_loss(y, p)
                ll_reps = [log_loss(y, q) for q in reps]
                s_per = np.bincount(codes, weights=pl, minlength=nm)
                bs = [s_per[i].sum() / n_per[i].sum() for i in boot_idx]
                loss[(algo, sname)] = pl
                preds_store[(tname, algo, sname)] = (y, p)
                rows.append(dict(target=tname, algorithm=algo, feature_set=sname, strokes=len(d), positives=int(y.sum()), matches=nm,
                                 log_loss=pl.mean(), log_loss_lo=np.percentile(bs, 2.5), log_loss_hi=np.percentile(bs, 97.5),
                                 log_loss_sd_over_repeats=np.std(ll_reps), brier=brier_score_loss(y, p), auc=roc_auc_score(y, p),
                                 ece=ece(y, p), base_rate_log_loss=log_loss(y, np.full(len(d), y.mean()))))
                print(f'  {algo:9s} {sname:30s} loss {pl.mean():.4f} (95% {np.percentile(bs, 2.5):.4f} to {np.percentile(bs, 97.5):.4f})  '
                      f'Brier {rows[-1]["brier"]:.4f}  AUC {rows[-1]["auc"]:.3f}  ECE {rows[-1]["ece"]:.3f}')
            for a, b, label in (('M1 main (+ direction and d)', 'M0 hit-time only', 'direction and d add (M1 - M0)'),
                                ('M2 + landing-point features', 'M1 main (+ direction and d)', 'landing features add (M2 - M1)')):
                dl = loss[(algo, a)] - loss[(algo, b)]
                s_per = np.bincount(codes, weights=dl, minlength=nm)
                bs = [s_per[i].sum() / n_per[i].sum() for i in boot_idx]
                diffs.append(dict(target=tname, algorithm=algo, comparison=label, delta_log_loss=dl.mean(),
                                  ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5)))
                print(f'    {label:34s} [{algo}] change in log loss {dl.mean():+.4f} ({np.percentile(bs, 2.5):+.4f} to {np.percentile(bs, 97.5):+.4f})')
    res = pd.DataFrame(rows)
    res.round(4).to_csv(OUT / 'landing_comparison.csv', index=False)
    pd.DataFrame(diffs).round(4).to_csv(OUT / 'landing_differences.csv', index=False)

    # ---- figure: S2 log loss by feature set, and calibration of the boosting models
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.2), facecolor=SURF)
    ax = axes[0]
    ax.set_facecolor(SURF)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.xaxis.grid(True, color=GRID, lw=1, zorder=0)
    ax.set_axisbelow(True)
    s2 = res[res.target == 'S2']
    ypos, ylab = [], []
    y0 = 0
    for algo in ALGOS:
        for sname in F.FEATURE_SETS:
            r = s2[(s2.algorithm == algo) & (s2.feature_set == sname)].iloc[0]
            ax.plot([r.log_loss_lo, r.log_loss_hi], [y0, y0], color=COLORS[sname], lw=2, solid_capstyle='round', zorder=3)
            ax.plot(r.log_loss, y0, 'o', markersize=9, color=COLORS[sname], markeredgecolor=SURF, zorder=4)
            ax.text(r.log_loss_hi + .003, y0, f'{r.log_loss:.3f}  (AUC {r.auc:.2f})', va='center', color=MUTED, fontsize=8)
            ypos.append(y0)
            ylab.append(f'{algo}: {sname.split(" ")[0]}')
            y0 -= 1
        y0 -= .6
    ax.axvline(s2.base_rate_log_loss.iloc[0], color=MUTED, lw=1.2, ls=':', zorder=2)
    ax.set_yticks(ypos)
    ax.set_yticklabels(ylab, color=INK, fontsize=8.5)
    ax.set_xlim(0.2, 0.47)
    ax.tick_params(colors=MUTED, length=0, labelsize=8)
    ax.set_xlabel('log loss on matches the model has not seen (lower is better)', color=MUTED, fontsize=8)
    ax.set_title('S2 (won the point directly): what each feature group adds', loc='left', color=INK, fontsize=9.5, fontweight='bold')
    handles = [plt.Line2D([], [], marker='o', ls='', color=c, markersize=8, label=n) for n, c in COLORS.items()]
    handles.append(plt.Line2D([], [], color=MUTED, lw=1.2, ls=':', label='no features (overall rate)'))
    ax.legend(handles=handles, frameon=False, fontsize=8, loc='upper left')
    ax = axes[1]
    ax.set_facecolor(SURF)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(True, color=GRID, lw=1, zorder=0)
    ax.set_axisbelow(True)
    ax.plot([0, .8], [0, .8], color=INK, lw=1.2, zorder=2)
    for sname in ('M1 main (+ direction and d)', 'M2 + landing-point features'):
        y_, p_ = preds_store[('S2', 'boosting', sname)]
        g = pd.DataFrame({'y': y_, 'p': p_, 'q': pd.qcut(p_, 10, duplicates='drop')}).groupby('q', observed=True).agg(p=('p', 'mean'), y=('y', 'mean'))
        ax.plot(g.p, g.y, 'o-', color=COLORS[sname], lw=2, markersize=7, markeredgecolor=SURF, zorder=3, label=sname)
    ax.set_xlim(0, .8)
    ax.set_ylim(0, .8)
    ax.tick_params(colors=MUTED, length=0, labelsize=8)
    ax.set_xlabel('predicted probability of a direct win (average per decile)', color=MUTED, fontsize=8)
    ax.set_ylabel('share that actually won directly', color=MUTED, fontsize=8)
    ax.set_title('Calibration of the boosting models (on the line = well calibrated)', loc='left', color=INK, fontsize=9.5, fontweight='bold')
    ax.legend(frameon=False, fontsize=8, loc='upper left')
    fig.text(0.01, 0.985, 'Do the landing-point features improve the model?', color=INK, fontsize=13, fontweight='bold', va='top')
    fig.text(0.01, 0.945, 'ShuttleSet only. Whole matches held out; dot = score, line = 95% interval from resampling matches.', color=MUTED, fontsize=8.5, va='top')
    fig.tight_layout(rect=(0, 0, 1, .92))
    fig.savefig(OUT / 'landing_comparison.png', dpi=150, facecolor=SURF, bbox_inches='tight')
    print(f'\nwrote {OUT}')


if __name__ == '__main__':
    main()
