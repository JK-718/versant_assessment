"""Model definitions, tuning and evaluation for the utilization snapshots."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             mean_absolute_error, r2_score, roc_auc_score,
                             root_mean_squared_error)
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

SEED = 42

# ---------------------------------------------------------------- model zoo
CLASSIFIERS = {
    "Logistic regression": (
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        {"logisticregression__C": np.logspace(-3, 2, 20)},
    ),
    "Random forest": (
        RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=SEED),
        {"max_depth": [4, 6, 8, 12, None], "min_samples_leaf": [5, 10, 20, 50],
         "max_features": ["sqrt", 0.3, 0.5]},
    ),
    "XGBoost": (
        XGBClassifier(n_estimators=400, eval_metric="logloss", random_state=SEED, n_jobs=-1),
        {"max_depth": [2, 3, 4, 6], "learning_rate": [0.02, 0.05, 0.1],
         "min_child_weight": [1, 5, 10, 20], "subsample": [0.7, 0.85, 1.0],
         "colsample_bytree": [0.5, 0.7, 1.0], "reg_lambda": [1, 5, 10]},
    ),
}

REGRESSORS = {
    "Linear (ridge)": (
        make_pipeline(StandardScaler(), Ridge()),
        {"ridge__alpha": np.logspace(-2, 3, 20)},
    ),
    "Random forest": (
        RandomForestRegressor(n_estimators=400, n_jobs=-1, random_state=SEED),
        {"max_depth": [4, 6, 8, 12, None], "min_samples_leaf": [5, 10, 20, 50],
         "max_features": ["sqrt", 0.3, 0.5]},
    ),
    # Tweedie loss suits zero-inflated, right-skewed spend
    "XGBoost (Tweedie)": (
        XGBRegressor(n_estimators=400, objective="reg:tweedie", random_state=SEED, n_jobs=-1),
        {"max_depth": [2, 3, 4, 6], "learning_rate": [0.02, 0.05, 0.1],
         "min_child_weight": [1, 5, 10, 20], "subsample": [0.7, 0.85, 1.0],
         "colsample_bytree": [0.5, 0.7, 1.0], "reg_lambda": [1, 5, 10],
         "tweedie_variance_power": [1.2, 1.5, 1.8]},
    ),
}


def tune(estimator, param_dist, X, y, groups, scoring, n_iter=25, n_splits=5):
    """Randomized search with member-grouped folds (a member's snapshots never straddle folds)."""
    n_combos = int(np.prod([len(v) for v in param_dist.values()]))
    search = RandomizedSearchCV(
        estimator, param_dist, n_iter=min(n_iter, n_combos), scoring=scoring,
        cv=GroupKFold(n_splits=n_splits), random_state=SEED, n_jobs=-1, refit=True,
    )
    search.fit(X, y, groups=groups)
    return search


# ---------------------------------------------------------------- metrics
def classification_metrics(y, p, threshold=0.5) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    top = np.argsort(-p)[: max(1, int(len(p) * 0.1))]
    return {
        "ROC AUC": roc_auc_score(y, p),
        "PR AUC": average_precision_score(y, p),
        "Log loss": log_loss(y, p),
        "Brier": brier_score_loss(y, p),
        "Top-decile precision": y[top].mean(),
        "Top-decile lift": y[top].mean() / y.mean(),
        "Predicted rate": p.mean(),
        "Actual rate": y.mean(),
    }


def regression_metrics(y, yhat) -> dict:
    yhat = np.clip(yhat, 0, None)
    top = np.argsort(-yhat)[: max(1, int(len(yhat) * 0.1))]
    return {
        "MAE": mean_absolute_error(y, yhat),
        "RMSE": root_mean_squared_error(y, yhat),
        "R²": r2_score(y, yhat),
        "Spearman": spearmanr(y, yhat).statistic if np.ptp(yhat) > 0 else np.nan,
        "Top-decile share of spend": y[top].sum() / y.sum(),
        "Predicted total": yhat.sum(),
        "Actual total": y.sum(),
    }


def decile_table(y, score, n=10) -> pd.DataFrame:
    """Actual vs predicted by predicted-score decile (decile 1 = highest predicted)."""
    d = pd.DataFrame({"y": y, "score": score})
    d["decile"] = pd.qcut(d["score"].rank(method="first", ascending=False), n, labels=range(1, n + 1))
    return d.groupby("decile", observed=True).agg(
        members=("y", "size"), predicted=("score", "mean"), actual=("y", "mean"), actual_sum=("y", "sum"),
    )
