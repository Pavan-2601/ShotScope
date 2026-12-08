"""The frozen ShotScope model: train on ShuttleSet, save, load, predict.

Decisions frozen here (set by the team, not by the test set):
  * target      S2, the smash won the point directly (1) vs was returned (0)
  * features    M1 = hit-time features + flight direction and d; no landing-point information
  * smashes     smash and wrist smash are modelled SEPARATELY: one gradient-boosting model per kind
  * settings    the settings chosen by the 5-fold grouped search on ShuttleSet (see shotscope_full_analysis.ipynb)
  * data        ShuttleSet only (data/clean/); ShuttleSet22 is never read here

Usage:
    python modeling/train_final.py            # fits and saves modeling/models/final_model.joblib + manifest.json
    import final_model as FM; bundle = FM.load(); p = FM.predict(frame, bundle)
"""
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features as F  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402

REPO = HERE.parent
MODEL_DIR = HERE / 'models'
TARGET = 'S2_won_directly'
FEATURE_SET = 'M1 main (+ direction and d)'
KINDS = ('smash', 'wrist smash')
PARAMS = {'max_depth': 5, 'learning_rate': 0.05, 'min_samples_leaf': 40, 'max_iter': 150, 'l2_regularization': 2.0}


def make_model(num, cat, params=PARAMS):
    steps = []
    if num:
        steps.append(('n', StandardScaler(), num))
    if cat:
        steps.append(('c', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat))
    est = HistGradientBoostingClassifier(max_depth=params['max_depth'], learning_rate=params['learning_rate'], max_iter=params['max_iter'],
                                         l2_regularization=params['l2_regularization'], min_samples_leaf=params['min_samples_leaf'], random_state=0)
    return make_pipeline(ColumnTransformer(steps), est)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def training_frame():
    """The training strokes: ShuttleSet smash-type strokes with an S2 label and every feature present."""
    return F.usable(F.build_frame('train'), TARGET)


def train(save=True):
    num, cat = F.columns_of(FEATURE_SET)
    d = training_frame()
    models, counts = {}, {}
    for kind in KINDS:
        sub = d[d.smash_kind == kind]
        models[kind] = make_model(num, cat).fit(sub[num + cat], sub[TARGET].astype(int).values)
        counts[kind] = {'strokes': int(len(sub)), 'direct_wins': int(sub[TARGET].sum()), 'matches': int(sub.video.nunique())}
    manifest = {
        'created': time.strftime('%Y-%m-%d %H:%M:%S'),
        'target': TARGET, 'feature_set': FEATURE_SET, 'numeric_features': num, 'categorical_features': cat,
        'kinds': list(KINDS), 'params': PARAMS, 'training_counts': counts,
        'training_data_sha256': {f: _sha256(REPO / 'data' / 'clean' / f) for f in ('smashes_clean.csv', 'strokes_clean.csv')},
        'player_attributes_sha256': _sha256(REPO / 'data' / 'external' / 'player_attributes.csv'),
        'versions': {'python': platform.python_version(), 'scikit-learn': sklearn.__version__, 'numpy': np.__version__, 'pandas': pd.__version__},
    }
    bundle = {'models': models, 'numeric': num, 'categorical': cat, 'manifest': manifest}
    if save:
        MODEL_DIR.mkdir(exist_ok=True)
        joblib.dump(bundle, MODEL_DIR / 'final_model.joblib')
        (MODEL_DIR / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return bundle


def load():
    return joblib.load(MODEL_DIR / 'final_model.joblib')


def predict(frame, bundle=None):
    """P(smash wins the point directly) for each row of a frame built by features.build_frame().

    Each row is scored by the model for its own kind (smash / wrist smash). Rows of another kind get NaN. Missing feature values
    (for example the reach inputs of a flagged rally) are handled by the boosting model's own treatment of missing values.
    """
    bundle = bundle or load()
    cols = bundle['numeric'] + bundle['categorical']
    out = pd.Series(np.nan, index=frame.index)
    for kind, model in bundle['models'].items():
        m = frame.smash_kind == kind
        if m.any():
            out[m] = model.predict_proba(frame.loc[m, cols])[:, 1]
    return out
