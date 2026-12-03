"""Checks on the landing-feature comparison.  Run after compare_landing_features.py:  python modeling/test_modeling.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

import features as F

FAILED = []


def check(name, cond, detail=''):
    print(('PASS  ' if cond else 'FAIL  ') + name + (f'  [{detail}]' if detail else ''))
    if not cond:
        FAILED.append(name)


LANDING = set(F.GROUPS['landing-point features'][0] + F.GROUPS['landing-point features'][1])
DIRECTION = set(F.GROUPS['direction and d'][0])
sets = {n: set(sum(F.columns_of(n), [])) for n in F.FEATURE_SETS}
m0, m1, m2 = (sets[n] for n in F.FEATURE_SETS)

check('no feature set contains an outcome column', all(not (s & F.OUTCOME_COLUMNS) for s in sets.values()))
check('M0 uses no landing information and no flight direction', not (m0 & LANDING) and not (m0 & DIRECTION))
check('M1 adds the flight direction and d but nothing landing-point', DIRECTION <= m1 and not (m1 & LANDING))
check('M2 adds the landing-point features', LANDING <= m2)
check('the feature sets are nested: M0 within M1 within M2', m0 < m1 < m2)
check('no feature is built from the next stroke (t_next, later strokes)', not any(('t_next' in c or 'later_real' in c) for s in sets.values() for c in s))

res = pd.read_csv(Path(__file__).resolve().parent / 'results' / 'landing_comparison.csv')
check('results cover 2 targets x 2 algorithms x 3 feature sets', len(res) == 12)
check('every feature set is scored on the same strokes within a target', res.groupby('target').strokes.nunique().max() == 1)
check('every score uses 44 matches held out in whole', (res.matches == 44).all())
for algo in ('logistic', 'boosting'):
    r = res[(res.target == 'S2') & (res.algorithm == algo)].set_index('feature_set').log_loss
    check(f'S2 {algo}: log loss falls from M0 to M1 to M2', r.iloc[0] > r.iloc[1] > r.iloc[2], ' > '.join(f'{v:.3f}' for v in r))
check('all models beat the overall rate on S2', (res[res.target == 'S2'].log_loss < res[res.target == 'S2'].base_rate_log_loss).all())
check('calibration error stays small (under 0.04) for every model', (res.ece < 0.04).all(), f'max {res.ece.max():.3f}')

print(f'\n{len(FAILED)} check(s) failed' if FAILED else '\nall checks passed')
sys.exit(1 if FAILED else 0)
