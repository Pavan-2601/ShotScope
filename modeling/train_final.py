"""Fit the frozen ShotScope model on ShuttleSet and save it (modeling/models/). Reads ShuttleSet only, never ShuttleSet22.

    python modeling/train_final.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import final_model as FM  # noqa: E402

if __name__ == '__main__':
    b = FM.train(save=True)
    m = b['manifest']
    print(f'saved {FM.MODEL_DIR / "final_model.joblib"}')
    print(f'feature set : {m["feature_set"]} ({len(m["numeric_features"])} numeric + {len(m["categorical_features"])} categorical)')
    print(f'settings    : {m["params"]}')
    for kind, c in m['training_counts'].items():
        print(f'{kind:12s}: {c["strokes"]:,} strokes, {c["direct_wins"]} direct wins, {c["matches"]} matches')
    print('data hashes :', {k: v[:12] for k, v in m['training_data_sha256'].items()})
