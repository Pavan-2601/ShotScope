"""A simple kinematic reach check, used by the smash simulator in the interface.

For a smash with hit point H, landing point L and the opponent at O when it is hit, the shuttle flies from H to L at a constant speed. The opponent
runs in a straight line at speed v and can hit the shuttle if it is within `reach` metres of them. The smash is "returned" if some point on the
flight line after the net can be reached no later than the shuttle gets there; otherwise it is "won directly". The slack (shuttle time minus the
opponent's time at the best point, in seconds) is the score: negative = out of reach.

v and reach are the only two assumptions; they are chosen on ShuttleSet only, and ShuttleSet22 is used only to report how well that setting does.
It is an illustration of the reach idea, not the model.
"""
import numpy as np

SHUTTLE_SPEED = {'smash': 22.5, 'wrist smash': 20.5}      # median observed speeds of returned smashes in ShuttleSet (m/s)
COLS = ['hit_x_m', 'hit_y_m', 'land_x_m', 'land_y_m', 'opp_x_m', 'opp_y_m']


def slack(df, vo, reach):
    ok = np.isfinite(df[COLS]).all(axis=1).values
    d = df[ok]
    Hx, Hy, Lx, Ly, Ox, Oy = [d[c].values for c in COLS]
    vs = d.smash_kind.map(SHUTTLE_SPEED).values
    Ld = np.hypot(Lx - Hx, Ly - Hy)
    T = Ld / vs
    uNet = np.clip((6.7 - Hy) / np.where(np.abs(Ly - Hy) < 1e-9, 1e-9, Ly - Hy), 0, 1)
    u = uNet[:, None] + (1 - uNet[:, None]) * np.linspace(0, 1, 60)[None, :]
    Px, Py = Hx[:, None] + u * (Lx - Hx)[:, None], Hy[:, None] + u * (Ly - Hy)[:, None]
    need = np.maximum(0, np.hypot(Px - Ox[:, None], Py - Oy[:, None]) - reach) / vo
    return ok, (u * T[:, None] - need).max(axis=1)


def evaluate(df, vo, reach, label='S2_won_directly'):
    from sklearn.metrics import roc_auc_score
    ok, s = slack(df, vo, reach)
    d = df[ok]
    m = d[label].notna().values
    y = d[label].values[m].astype(int)                     # 1 = won directly
    won = (s[m] < 0).astype(int)
    tp, fn, tn, fp = ((won == 1) & (y == 1)).sum(), ((won == 0) & (y == 1)).sum(), ((won == 0) & (y == 0)).sum(), ((won == 1) & (y == 0)).sum()
    return {'vo': vo, 'reach': reach, 'n': int(len(y)), 'balanced_accuracy': float((tp / (tp + fn) + tn / (tn + fp)) / 2), 'won_found': float(tp / (tp + fn)),
            'returned_ok': float(tn / (tn + fp)), 'auc': float(roc_auc_score(y, -s[m]))}


def choose(train, speeds=(2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 7, 8), reaches=(0, 0.25, 0.5, 0.75, 1.0, 1.5)):
    """The (speed, reach) pair with the best balanced accuracy on the training strokes."""
    rows = [evaluate(train, v, r) for v in speeds for r in reaches]
    return max(rows, key=lambda r: r['balanced_accuracy'])
