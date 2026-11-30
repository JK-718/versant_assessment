"""Train and use the member utilization models.

    from src.predictor import train, predict
    model = train(model_type="xgb", target="likelihood")
    predict(model, {"MemberAge": 45, "hist_visits": 2, "days_since_last_visit": 12})

Targets: "likelihood" = P(any service in the next 30 days), "cost" = plan paid in the next 30 days.
Features not supplied to `predict` are filled with the training median.
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from claims_model.data import load_clean
from claims_model.features import FEATURE_SETS, build_snapshots

FEATURES = FEATURE_SETS["Demographics + history"]
TARGETS = {"likelihood": "y_any", "cost": "y_pay"}
TRAIN_CUTOFFS = ["2026-03-01", "2026-03-15", "2026-04-01", "2026-04-15", "2026-05-01"]
TREE = dict(n_estimators=400, max_depth=3, learning_rate=0.02, colsample_bytree=0.7, random_state=42)


def make_estimator(model_type, target):
    if target == "likelihood":
        return {
            "linear": make_pipeline(StandardScaler(), LogisticRegression(C=50, max_iter=5000)),
            "rf": RandomForestClassifier(n_estimators=400, max_depth=8, min_samples_leaf=10,
                                         max_features=0.5, n_jobs=-1, random_state=42),
            "xgb": XGBClassifier(**TREE, min_child_weight=5),
        }[model_type]
    return {
        "linear": make_pipeline(StandardScaler(), Ridge(alpha=1.3)),
        "rf": RandomForestRegressor(n_estimators=400, max_depth=8, min_samples_leaf=10,
                                    max_features=0.5, n_jobs=-1, random_state=42),
        "xgb": XGBRegressor(**TREE, min_child_weight=10, reg_lambda=10,
                            objective="reg:tweedie", tweedie_variance_power=1.2),
    }[model_type]


def load_snapshots(cutoffs=TRAIN_CUTOFFS, horizon_days=30):
    _, lines, members = load_clean()
    return build_snapshots(lines, members, pd.to_datetime(cutoffs), horizon_days)


def train(model_type="xgb", target="likelihood", data=None):
    data = load_snapshots() if data is None else data
    model = make_estimator(model_type, target).fit(data[FEATURES], data[TARGETS[target]])
    return {"model": model, "model_type": model_type, "target": target,
            "defaults": data[FEATURES].median()}


def predict(bundle, features):
    X = pd.DataFrame([features] if isinstance(features, dict) else features)
    X = X.reindex(columns=FEATURES).fillna(bundle["defaults"])
    if bundle["target"] == "likelihood":
        return bundle["model"].predict_proba(X)[:, 1]
    return np.clip(bundle["model"].predict(X), 0, None)


def score_members(bundle, as_of="2026-06-01"):
    """Score every member known on `as_of`, using their claims history up to that date."""
    snap = load_snapshots([as_of])
    return pd.DataFrame({"MemberId": snap["MemberId"], bundle["target"]: predict(bundle, snap[FEATURES])})


def save(bundle, path):
    joblib.dump(bundle, path)


def load(path):
    return joblib.load(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train or run the member utilization models.")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--model", choices=["linear", "rf", "xgb"], default="xgb")
    t.add_argument("--target", choices=list(TARGETS), default="likelihood")
    t.add_argument("--out", required=True)
    pr = sub.add_parser("predict")
    pr.add_argument("--bundle", required=True)
    pr.add_argument("--features", required=True, help='JSON, e.g. \'{"MemberAge": 45, "hist_visits": 2}\'')
    s = sub.add_parser("score")
    s.add_argument("--bundle", required=True)
    s.add_argument("--as-of", default="2026-06-01")
    s.add_argument("--out", required=True)
    args = p.parse_args()

    if args.cmd == "train":
        save(train(args.model, args.target), args.out)
        print(f"Saved {args.model} {args.target} model to {args.out}")
    elif args.cmd == "predict":
        print(predict(load(args.bundle), json.loads(args.features))[0])
    else:
        score_members(load(args.bundle), args.as_of).to_csv(args.out, index=False)
        print(f"Wrote scores to {args.out}")
