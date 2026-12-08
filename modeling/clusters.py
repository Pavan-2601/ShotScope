"""Shot clusters for the ShotScope analysis. DEFINED ON SHUTTLESET (training) ONLY; the definitions are frozen and then applied unchanged to ShuttleSet22.

Two definitions, as planned:

  1. Zone-pair clusters (interpretable). A smash is described by where it was hit from and where it landed, using the annotated court zones.
       origin zone   hit_area    3 rear-left, 9 rear-centre, 4 rear-right, 5 mid-left, 8 mid-centre, 6 mid-right
       landing zone  landing_area  6 left, 8 centre, 5 right   (opponent's half; left/right = low/high x_m)
     Strokes from or to any other zone (about 10%) are not in a cluster. The direction label (straight, cross-court, ...) is derived.
  2. Data-driven clusters (comparison). HDBSCAN on the four coordinates (hit x, hit y, landing x, landing y, in metres), fitted on
     ShuttleSet; test strokes get the label of their nearest training stroke if it is close enough, else noise.

For every cluster the outcome shares (won directly, returned, shooter error), the rally-win share (S1), and Wilson intervals are
computed; clusters under the minimum count are marked, not hidden.
"""
import numpy as np
import pandas as pd
from scipy import stats

MIN_COUNT = 10      # a rate is shown only with at least this many smashes behind it (team decision)
THIN = 30           # 10 to 29: shown, marked "thin evidence"

ORIGIN = {3: 'rear-left', 9: 'rear-centre', 4: 'rear-right', 5: 'mid-left', 8: 'mid-centre', 6: 'mid-right'}
LANDING = {6: 'left', 8: 'centre', 5: 'right'}
ORIGIN_SIDE = {3: 'left', 9: 'centre', 4: 'right', 5: 'left', 8: 'centre', 6: 'right'}


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def direction(origin_zone, landing_zone):
    o, l = ORIGIN_SIDE[origin_zone], LANDING[landing_zone]
    if o == 'centre':
        return 'from the middle to ' + ('the middle' if l == 'centre' else 'a side')
    if l == 'centre':
        return 'to the middle'
    return 'straight' if o == l else 'cross-court'


def zone_pair(df):
    """Zone-pair cluster label per stroke ('' when the stroke is outside the six origin zones or three landing zones)."""
    o = df.hit_area.map(ORIGIN)
    l = df.landing_area.map(LANDING)
    lab = (o + ' to ' + l)
    return lab.fillna('')


def zone_pair_table():
    rows = []
    for oz, on in ORIGIN.items():
        for lz, ln in LANDING.items():
            rows.append({'cluster': f'{on} to {ln}', 'origin': on, 'landing': ln, 'direction': direction(oz, lz), 'depth': on.split('-')[0]})
    return pd.DataFrame(rows)


def summarise(df, labels, season):
    """One row per cluster: counts of each smash result, S2 and S1 rates with Wilson intervals, evidence flags, mean reach d."""
    d = df.assign(cluster=labels)
    d = d[d.cluster != '']
    rows = []
    for c, g in d.groupby('cluster'):
        res = g.smash_result
        won, ret, err = int((res == 'won_directly').sum()), int((res == 'returned').sum()), int((res == 'shooter_error').sum())
        n2 = won + ret
        lo, hi = wilson(won, n2)
        s1 = g.S1_rally_won.dropna()
        s1lo, s1hi = wilson(int(s1.sum()), len(s1))
        rows.append({'season': season, 'cluster': c, 'smashes': len(g), 'won_directly': won, 'returned': ret, 'shooter_error': err, 's2_n': n2,
                     's2_rate': won / n2 if n2 else np.nan, 's2_lo': lo, 's2_hi': hi, 'error_share': err / max(won + ret + err, 1),
                     's1_n': len(s1), 's1_rate': s1.mean() if len(s1) else np.nan, 's1_lo': s1lo, 's1_hi': s1hi,
                     'mean_d': g.d_m.mean(), 'wrist_share': (g.smash_kind == 'wrist smash').mean(),
                     'evidence': 'enough' if n2 >= THIN else 'thin evidence' if n2 >= MIN_COUNT else 'below minimum'})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ data-driven clusters
COORD = ['hit_x_m', 'hit_y_m', 'land_x_m', 'land_y_m']


def fit_hdbscan(train, min_cluster_size=60, min_samples=15):
    """Fit HDBSCAN on ShuttleSet strokes with all four coordinates. Returns the model's labels (index-aligned) and the labelled core strokes."""
    from sklearn.cluster import HDBSCAN
    ok = train[COORD].notna().all(axis=1)
    X = train.loc[ok, COORD].to_numpy()
    model = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples).fit(X)
    lab = pd.Series(-1, index=train.index)
    lab[ok] = model.labels_
    core = X[model.labels_ >= 0]
    core_lab = model.labels_[model.labels_ >= 0]
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=2).fit(X)
    dist = nn.kneighbors(X)[0][:, 1]
    cap = float(np.percentile(dist, 99))          # a new stroke farther than this from every training stroke is noise
    return {'labels': lab, 'core': core, 'core_labels': core_lab, 'cap': cap, 'min_cluster_size': min_cluster_size, 'min_samples': min_samples}


def assign_hdbscan(frame, fit):
    """Label strokes of any dataset with the frozen HDBSCAN clusters (nearest training core stroke within the distance cap)."""
    from sklearn.neighbors import NearestNeighbors
    ok = frame[COORD].notna().all(axis=1)
    lab = pd.Series(-1, index=frame.index)
    if ok.any():
        nn = NearestNeighbors(n_neighbors=1).fit(fit['core'])
        dist, idx = nn.kneighbors(frame.loc[ok, COORD].to_numpy())
        l = fit['core_labels'][idx[:, 0]]
        l = np.where(dist[:, 0] <= fit['cap'], l, -1)
        lab[ok] = l
    return lab


def hdbscan_names(fit, train):
    """Human-readable names from each cluster's mean hit and landing position (x across the court, y along it)."""
    names = {}
    for c in sorted(set(fit['labels']) - {-1}):
        g = train[fit['labels'] == c]
        hx, hy, lx, ly = g.hit_x_m.mean(), g.hit_y_m.mean(), g.land_x_m.mean(), g.land_y_m.mean()
        side = lambda x: 'left' if x < 2.4 else 'right' if x > 3.7 else 'centre'
        names[c] = f'H{c}: {"rear" if hy < 1.2 else "mid"} {side(hx)} to {side(lx)}'
    return names


def fit_kmeans(train, ks=range(4, 13), seed=0):
    """Data-driven comparison: k-means on the four coordinates, k chosen by silhouette on ShuttleSet. Returns the model and the silhouette table."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    ok = train[COORD].notna().all(axis=1)
    X = train.loc[ok, COORD].to_numpy()
    scores, models = {}, {}
    for k in ks:
        m = KMeans(k, n_init=10, random_state=seed).fit(X)
        scores[k] = float(silhouette_score(X, m.labels_, sample_size=2500, random_state=seed))
        models[k] = m
    best = max(scores, key=scores.get)
    return {'model': models[best], 'k': best, 'silhouette': scores}


def assign_kmeans(frame, fit):
    ok = frame[COORD].notna().all(axis=1)
    lab = pd.Series(-1, index=frame.index)
    if ok.any():
        lab[ok] = fit['model'].predict(frame.loc[ok, COORD].to_numpy())
    return lab


def kmeans_names(fit):
    """Name each k-means cluster from its centre: depth of the hit, side of the hit and of the landing (left/right = low/high x_m)."""
    side = lambda x: 'left' if x < 2.4 else 'right' if x > 3.7 else 'centre'
    names = {}
    for c, (hx, hy, lx, ly) in enumerate(fit['model'].cluster_centers_):
        names[c] = f'K{c}: {"rear" if hy < 1.2 else "mid"} {side(hx)} to {side(lx)}' + (' (short)' if ly < 9.0 else '')
    return names


def tau(a, b):
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 3:
        return (np.nan, np.nan)
    t = stats.kendalltau(a[ok], b[ok])
    return (float(t.statistic), float(t.pvalue))
