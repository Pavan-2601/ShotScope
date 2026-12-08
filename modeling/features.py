"""Feature builder for the modelling experiments. Experiments use the training data only (ShuttleSet, data/clean/);
the held-out ShuttleSet22 data (dataset='test') is read only by evaluate_test.py.

The three feature sets differ in how much of the landing point they use, because for a smash that the opponent returned the
recorded "landing" point is where the opponent met the shuttle (it equals the next stroke's hit point), so landing-point
features partly record the outcome:

    M0  hit-time only : rally context, opponent position, shooter and hit position, timing, static attributes. No landing information.
    M1  main          : M0 + flight direction and d (the opponent's distance to the line of flight).
    M2  with landing  : M1 + landing-point features (landing zone, landing coordinates, flight length, the opponent's distance to
                        the landing point, offsets between landing and opponent).

Never use outcome columns (S1, S2, smash_result, t_next_*, later_real_strokes, ...) as features.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'EDA'))
import eda_all as E  # noqa: E402  (add_reach and add_context are reused)

V_MED = 21.6  # median observed shuttle speed of returned smash-type strokes in the training data (m/s)

GROUPS = {
    'context': (['wrist', 'ball_round', 'score_diff_before', 'shooter_score_before', 'aroundhead', 'backhand'], ['prev_group']),
    'opponent position': (['opp_x_m', 'opp_y_m', 'opp_home_m', 'hit_to_opp_m'], []),
    'shooter and hit position': (['shooter_x_m', 'shooter_y_m', 'hit_x_m', 'hit_y_m', 'shooter_hit_dx', 'shooter_hit_dy'], []),
    'timing': (['t_since_prev_s', 't_hat_s'], []),
    'static attributes': (['women', 'shooter_height', 'opp_height', 'height_diff', 'shooter_left', 'opp_left'], []),
    'direction and d': (['flight_angle', 'd_m', 'd_over_15', 'd_over_25'], []),
    'landing-point features': (['land_x_m', 'land_y_m', 'flight_m', 'opp_to_landing_m', 'land_minus_opp_x', 'land_minus_opp_y'], ['zone_group']),
}
HIT_TIME = ['context', 'opponent position', 'shooter and hit position', 'timing', 'static attributes']
FEATURE_SETS = {
    'M0 hit-time only': HIT_TIME,
    'M1 main (+ direction and d)': HIT_TIME + ['direction and d'],
    'M2 + landing-point features': HIT_TIME + ['direction and d', 'landing-point features'],
}
OUTCOME_COLUMNS = {'S1_rally_won', 'S2_won_directly', 'smash_result', 't_next_for_smash_s', 't_next_s', 'later_real_strokes',
                   'rally_winner', 'end_reason', 'end_category', 'landing_height'}


def columns_of(set_name):
    num, cat = [], []
    for g in FEATURE_SETS[set_name]:
        num += GROUPS[g][0]
        cat += GROUPS[g][1]
    num, cat = list(dict.fromkeys(num)), list(dict.fromkeys(cat))
    assert not (set(num + cat) & OUTCOME_COLUMNS), 'an outcome column is in the feature list'
    return num, cat


DATASETS = {'train': ('clean', 'player_attributes.csv'),                       # ShuttleSet
            'test': ('clean_shuttleset22', 'player_attributes_shuttleset22.csv')}  # ShuttleSet22: only for the final, one-shot evaluation


def build_frame(dataset='train'):
    """One row per smash-type stroke, with every prototype feature. Default: the training data (ShuttleSet).

    dataset='test' reads the held-out ShuttleSet22 data and must only be used by evaluate_test.py.
    """
    folder, attributes = DATASETS[dataset]
    data = REPO / 'data'
    sm = pd.read_csv(data / folder / 'smashes_clean.csv')
    st = pd.read_csv(data / folder / 'strokes_clean.csv')
    att = pd.read_csv(data / 'external' / attributes).set_index('player_name')
    d = E.add_reach(sm, V_MED).merge(E.add_context(st), on=['rally_id', 'ball_round'], how='left')
    H = d[['hit_x_m', 'hit_y_m']].to_numpy(float)
    L = d[['land_x_m', 'land_y_m']].to_numpy(float)
    O = d[['opp_x_m', 'opp_y_m']].to_numpy(float)
    d['opp_to_landing_m'] = np.hypot(*(O - L).T)
    d['land_minus_opp_x'] = L[:, 0] - O[:, 0]
    d['land_minus_opp_y'] = L[:, 1] - O[:, 1]
    d['flight_angle'] = np.degrees(np.arctan2(L[:, 0] - H[:, 0], L[:, 1] - H[:, 1]))
    d['d_over_15'] = (d.d_m - 1.5).clip(lower=0)
    d['d_over_25'] = (d.d_m - 2.5).clip(lower=0)
    d['wrist'] = (d.smash_kind == 'wrist smash').astype(int)
    d['zone_group'] = np.where(d.landing_area.isin([5, 6, 8]), d.landing_area.astype('Int64').astype(str), 'other')
    d['prev_group'] = d.prev_type.where(d.prev_type.isin(['lob', 'clear', 'push', 'long service']), 'other').fillna('other')
    d['shooter_hit_dx'] = d.hit_x_m - d.shooter_x_m
    d['shooter_hit_dy'] = d.hit_y_m - d.shooter_y_m
    d['women'] = (d.gender == 'women').astype(int)
    for who, col in (('shooter', 'player_name'), ('opp', 'opponent_name')):
        d[f'{who}_height'] = d[col].map(att.height_cm)
        d[f'{who}_left'] = (d[col].map(att.handedness) == 'left').astype(int)
    d['height_diff'] = d.shooter_height - d.opp_height
    d['aroundhead'] = d.aroundhead.fillna(0)
    d['backhand'] = d.backhand.fillna(0)
    return d


def usable(d, target):
    """Rows with a label and every feature of every set, so all feature sets are scored on the same strokes."""
    need = set()
    for name in FEATURE_SETS:
        num, cat = columns_of(name)
        need |= set(num) | set(cat)
    need = [c for c in need if c not in ('zone_group', 'prev_group')] + [target, 'video']
    return d.dropna(subset=need).reset_index(drop=True)
