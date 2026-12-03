"""Reproduce the 8-detector comparison from the notebook.

This is the slow path (LOF and One-Class SVM). The shipped model does not need it.
"""

import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import RobustScaler

from src.config import MODEL_COLS, RANDOM_STATE, V_COLS
from src.detectors import (
    autoencoder_error,
    isolation_forest_model,
    isolation_forest_scores,
    lof_scores,
    one_class_svm_scores,
    pca_reconstruction_error,
    robust_z_scores,
    z_norm_from_train,
)
from src.metrics import evaluate_scores


def rank_v_features(val_df):
    """Single-feature PR-AUC on val. Used only to record which V columns separate fraud."""
    from sklearn.metrics import roc_auc_score

    rows = []
    y = val_df["Class"].values
    for col in V_COLS:
        values = val_df[col].values
        rows.append(
            {
                "Feature": col,
                "Single_ROC_AUC": max(roc_auc_score(y, values), 1.0 - roc_auc_score(y, values)),
                "Single_PR_AUC": max(
                    average_precision_score(y, values),
                    average_precision_score(y, -values),
                ),
            }
        )
    return pd.DataFrame(rows).sort_values("Single_PR_AUC", ascending=False).reset_index(drop=True)


def run_comparison(train_fe, val_fe):
    y_val = val_fe["Class"].values
    ranked = rank_v_features(val_fe)
    print("Top 8 V features by single-feature PR-AUC:", ranked["Feature"].head(8).tolist())

    scaler = RobustScaler()
    X_train = scaler.fit_transform(train_fe[MODEL_COLS])
    X_val = scaler.transform(val_fe[MODEL_COLS])
    rows = []

    rng = np.random.RandomState(RANDOM_STATE)
    rows.append(evaluate_scores("1a. Baseline: Random", y_val, rng.rand(len(val_fe))))
    rows.append(evaluate_scores("1b. Baseline: Higher Amount", y_val, val_fe["Amount"].values))
    print(rows[-2]["Detector"], f"{rows[-2]['PR-AUC']:.4f}")
    print(rows[-1]["Detector"], f"{rows[-1]['PR-AUC']:.4f}")

    X_train_raw = train_fe[MODEL_COLS].values
    X_val_raw = val_fe[MODEL_COLS].values
    rows.append(
        evaluate_scores(
            "2. Statistical: Robust Z-Score",
            y_val,
            robust_z_scores(X_train_raw, X_val_raw),
        )
    )
    print(rows[-1]["Detector"], f"{rows[-1]['PR-AUC']:.4f}")

    best_pca = None
    for n_components in (2, 5, 10, 15, 20, 25):
        err_val = pca_reconstruction_error(X_train, X_val, n_components)
        pr = average_precision_score(y_val, err_val)
        print(f"  PCA k={n_components:2d}  PR-AUC={pr:.4f}")
        if best_pca is None or pr > best_pca[0]:
            err_train = pca_reconstruction_error(X_train, X_train, n_components)
            best_pca = (pr, n_components, err_train, err_val)
    rows.append(evaluate_scores(f"3. PCA Recon (k={best_pca[1]})", y_val, best_pca[3]))

    best_iso = None
    for n_estimators in (100, 200, 300):
        for max_samples in (256, 512, 1024, 2048):
            model = isolation_forest_model(X_train, n_estimators, max_samples)
            scores = isolation_forest_scores(model, X_val)
            pr = average_precision_score(y_val, scores)
            print(f"  IF trees={n_estimators} samples={max_samples}  PR-AUC={pr:.4f}")
            if best_iso is None or pr > best_iso[0]:
                best_iso = (pr, n_estimators, max_samples, model, scores)
    iso_train = isolation_forest_scores(best_iso[3], X_train)
    rows.append(evaluate_scores("4. Isolation Forest", y_val, best_iso[4]))

    best_lof = None
    for k in (15, 30, 50, 100):
        t0 = time.time()
        scores = lof_scores(X_train, X_val, k)
        pr = average_precision_score(y_val, scores)
        print(f"  LOF k={k:<3d}  {time.time() - t0:.1f}s  PR-AUC={pr:.4f}")
        if best_lof is None or pr > best_lof[0]:
            best_lof = (pr, k, scores)
    rows.append(evaluate_scores(f"5. LOF (k={best_lof[1]})", y_val, best_lof[2]))

    best_svm = None
    X_train_10k = X_train[:10000]
    for nu in (0.005, 0.01, 0.05):
        for gamma in (0.01, 0.05, "scale"):
            scores, _ = one_class_svm_scores(X_train_10k, X_val, nu, gamma)
            pr = average_precision_score(y_val, scores)
            print(f"  SVM nu={nu} gamma={gamma}  PR-AUC={pr:.4f}")
            if best_svm is None or pr > best_svm[0]:
                best_svm = (pr, nu, gamma)
    scores, _ = one_class_svm_scores(X_train, X_val, best_svm[1], best_svm[2])
    rows.append(
        evaluate_scores(
            f"6. One-Class SVM (nu={best_svm[1]}, gamma={best_svm[2]})",
            y_val,
            scores,
        )
    )

    best_ae = None
    for bottleneck in (4, 8, 16):
        t0 = time.time()
        err_val, model = autoencoder_error(X_train, X_val, bottleneck)
        pr = average_precision_score(y_val, err_val)
        print(f"  AE bottleneck={bottleneck}  {time.time() - t0:.1f}s  PR-AUC={pr:.4f}")
        if best_ae is None or pr > best_ae[0]:
            err_train = np.mean((X_train - model.predict(X_train)) ** 2, axis=1)
            best_ae = (pr, bottleneck, err_train, err_val)
    rows.append(evaluate_scores(f"7. Autoencoder (bn={best_ae[1]})", y_val, best_ae[3]))

    z_iso = z_norm_from_train(iso_train, best_iso[4])
    z_pca = z_norm_from_train(np.log1p(best_pca[2]), np.log1p(best_pca[3]))
    z_ae = z_norm_from_train(np.log1p(best_ae[2]), np.log1p(best_ae[3]))
    ensembles = {
        "Equal (Iso + PCA + AE)": (z_iso + z_pca + z_ae) / 3.0,
        "Weighted (0.7 Iso + 0.2 PCA + 0.1 AE)": 0.7 * z_iso + 0.2 * z_pca + 0.1 * z_ae,
        "Weighted (0.85 Iso + 0.15 PCA)": 0.85 * z_iso + 0.15 * z_pca,
    }
    best_ens = None
    for name, scores in ensembles.items():
        pr = average_precision_score(y_val, scores)
        print(f"  Ensemble {name}  PR-AUC={pr:.4f}")
        if best_ens is None or pr > best_ens[0]:
            best_ens = (pr, name, scores)
    rows.append(evaluate_scores("8. Ensemble (Iso+PCA+AE)", y_val, best_ens[2]))

    return pd.DataFrame(rows).sort_values("PR-AUC", ascending=False).reset_index(drop=True)
