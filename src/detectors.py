"""Detectors from the lab. Every score is oriented so higher means more suspicious."""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler
from sklearn.svm import OneClassSVM

from src.config import RANDOM_STATE, TOP_V_FEATURES, WINNING_ISO


def robust_z_scores(X_train, X):
    med = np.median(X_train, axis=0)
    q75, q25 = np.percentile(X_train, [75, 25], axis=0)
    iqr = np.where((q75 - q25) < 1e-6, 1.0, q75 - q25)
    return np.max(np.abs(X - med) / iqr, axis=1)


def pca_reconstruction_error(X_train, X, n_components):
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    pca.fit(X_train)
    recon = pca.inverse_transform(pca.transform(X))
    return np.mean((X - recon) ** 2, axis=1)


def isolation_forest_model(X_train, n_estimators, max_samples):
    model = IsolationForest(
        n_estimators=n_estimators,
        max_samples=max_samples,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train)
    return model


def isolation_forest_scores(model, X):
    # score_samples is higher for normal points. Negate it.
    return -model.score_samples(X)


def lof_scores(X_train, X, n_neighbors):
    model = LocalOutlierFactor(n_neighbors=n_neighbors, novelty=True, n_jobs=-1)
    model.fit(X_train)
    return -model.score_samples(X)


def one_class_svm_scores(X_train, X, nu, gamma):
    model = OneClassSVM(nu=nu, gamma=gamma)
    model.fit(X_train)
    return -model.score_samples(X), model


def autoencoder_error(X_train, X, bottleneck):
    model = MLPRegressor(
        hidden_layer_sizes=(24, bottleneck, 24),
        activation="relu",
        batch_size=1024,
        max_iter=150,
        tol=1e-3,
        learning_rate_init=0.002,
        early_stopping=True,
        n_iter_no_change=5,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, X_train)
    return np.mean((X - model.predict(X)) ** 2, axis=1), model


def z_norm_from_train(train_scores, target_scores):
    center = np.mean(train_scores)
    scale = np.std(train_scores) + 1e-9
    return (target_scores - center) / scale


def fit_winning_model(train_df):
    """Isolation Forest on the 8 EDA features. Scaler is fit on train only."""
    scaler = RobustScaler()
    X_train = scaler.fit_transform(train_df[TOP_V_FEATURES])
    model = IsolationForest(**WINNING_ISO)
    model.fit(X_train)
    return model, scaler


def score_winning_model(model, scaler, df):
    X = scaler.transform(df[TOP_V_FEATURES])
    return isolation_forest_scores(model, X)
