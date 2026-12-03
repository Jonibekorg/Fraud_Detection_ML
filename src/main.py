"""Score every test transaction with the winning detector.

    python -m src.main --data-dir data --out results/submission.csv
    python -m src.main --data-dir data --compare
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import TOP_V_FEATURES
from src.detectors import fit_winning_model, score_winning_model
from src.metrics import evaluate_scores, operating_point
from src.preprocessing import drop_train_duplicates, engineer_features, load_splits


def parse_args():
    parser = argparse.ArgumentParser(description="Unsupervised credit-card fraud scoring")
    parser.add_argument("--data-dir", default="data", help="Folder with train.csv, val.csv, test.csv")
    parser.add_argument("--out", default="results/submission.csv", help="Where to write Id,score")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Also run all 8 detectors and write results/model_comparison_rerun.csv",
    )
    return parser.parse_args()


def write_submission(test_df, scores, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    submission = pd.DataFrame({"Id": test_df["Id"].values, "score": scores})
    if len(submission) != len(test_df):
        raise RuntimeError("Submission row count does not match test.csv")
    if submission["score"].isna().any() or not np.isfinite(submission["score"].to_numpy()).all():
        raise RuntimeError("Scores contain NaN or infinite values")
    submission.to_csv(out_path, index=False)
    return submission


def main():
    args = parse_args()
    train, val, test = load_splits(args.data_dir)
    train_clean = drop_train_duplicates(train)
    print(f"train {train.shape} -> {train_clean.shape} after dropping feature duplicates")
    print(f"val {val.shape} | frauds {int(val['Class'].sum())} | test {test.shape}")

    if args.compare:
        from src.compare import run_comparison

        train_fe = engineer_features(train_clean)
        val_fe = engineer_features(val)
        comparison = run_comparison(train_fe, val_fe)
        compare_path = Path("results/model_comparison_rerun.csv")
        compare_path.parent.mkdir(parents=True, exist_ok=True)
        comparison.to_csv(compare_path, index=False)
        print(comparison.round(4).to_string(index=False))
        print(f"Wrote {compare_path}")

    model, scaler = fit_winning_model(train_clean)
    val_scores = score_winning_model(model, scaler, val)
    test_scores = score_winning_model(model, scaler, test)
    metrics = evaluate_scores("IsoForest (Top 8 V)", val["Class"].values, val_scores)
    point = operating_point(val["Class"].values, val_scores)

    print("Winning detector: Isolation Forest on", ", ".join(TOP_V_FEATURES))
    for key, value in metrics.items():
        if key == "Detector":
            continue
        print(f"  {key}: {value:.4f}")
    print(
        f"  1% threshold={point['threshold']:.6f}  "
        f"TP={point['tp']} FP={point['fp']} FN={point['fn']} TN={point['tn']}"
    )

    submission = write_submission(test, test_scores, args.out)
    report_path = Path("results/val_metrics.json")
    report_path.write_text(json.dumps({"metrics": metrics, "operating_point": point}, indent=2))
    print(f"Wrote {args.out} ({len(submission)} rows) and {report_path}")


if __name__ == "__main__":
    main()
