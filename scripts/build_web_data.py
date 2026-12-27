"""Write web/data.js and web/forest.json for the review-desk page.

    python scripts/build_web_data.py --data-dir data

No transactions are exported. data.js holds only the sorted anomaly scores and the positions of the
frauds in the ranking; forest.json holds the fitted Isolation Forest so the page can score made-up input.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import TOP_V_FEATURES
from src.detectors import fit_winning_model, score_winning_model
from src.metrics import evaluate_scores
from src.preprocessing import drop_train_duplicates, load_splits


def export_forest(model, scaler):
    """Per node: feature (-1 = leaf), threshold, right child (left child is always the next node), leaf value.

    A leaf value is the path length scikit-learn uses: depth + average path length of its samples."""
    from sklearn.ensemble._iforest import _average_path_length as c

    feature, threshold, right, leaf, roots = [], [], [], [], []
    for est, feats in zip(model.estimators_, model.estimators_features_):
        t = est.tree_
        assert all(l in (-1, i + 1) for i, l in enumerate(t.children_left))
        depth = np.zeros(t.node_count, int)
        roots.append(len(feature))
        for i in range(t.node_count):
            is_leaf = t.children_left[i] == -1
            if not is_leaf:
                depth[t.children_left[i]] = depth[t.children_right[i]] = depth[i] + 1
            feature.append(-1 if is_leaf else int(feats[t.feature[i]]))
            threshold.append(0 if is_leaf else round(float(t.threshold[i]), 4))
            right.append(0 if is_leaf else int(t.children_right[i]))
            leaf.append(round(float(depth[i] + c([t.n_node_samples[i]])[0]), 3) if is_leaf else 0)
    return {
        "features": TOP_V_FEATURES,
        "center": [float(v) for v in scaler.center_],
        "scale": [float(v) for v in scaler.scale_],
        "c": float(c([model.max_samples_])[0]),
        "roots": roots, "feature": feature, "threshold": threshold, "right": right, "leaf": leaf,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    train, val, _ = load_splits(ap.parse_args().data_dir)
    model, scaler = fit_winning_model(drop_train_duplicates(train))
    scores = np.asarray(score_winning_model(model, scaler, val))
    y, amount = val["Class"].to_numpy(), val["Amount"].to_numpy()
    m = evaluate_scores("winner", y, scores)
    assert abs(m["PR-AUC"] - 0.802391551606566) < 1e-6, f"result changed: {m}"

    order, by_amount = np.argsort(-scores, kind="stable"), np.argsort(-amount, kind="stable")
    web = ROOT / "web"
    data = {
        "scores": [round(float(v), 3) for v in scores[order]],
        "fraud": [int(r) for r in np.flatnonzero(y[order] == 1)],
        "fraudByAmount": [int(r) for r in np.flatnonzero(y[by_amount] == 1)],
    }
    compact = dict(separators=(",", ":"))
    (web / "data.js").write_text("// Written by scripts/build_web_data.py. Scores and ranks only, no transactions.\n"
                                 "window.DATA=" + json.dumps(data, **compact) + ";\n")
    (web / "forest.json").write_text(json.dumps(export_forest(model, scaler), **compact))
    top = order[:100]
    print(m, "| share of fraud money in the top 100:", round(amount[top][y[top] == 1].sum() / amount[y == 1].sum(), 3))
    for name, group in (("normal median", val[y == 0]), ("fraud median", val[y == 1])):
        print(name, {f: round(float(group[f].median()), 2) for f in TOP_V_FEATURES})


if __name__ == "__main__":
    main()
