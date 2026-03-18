# src/training/train_flood.py
#
# Model: XGBoost Binary Classifier
#
# Key changes from previous version:
#   1. scale_pos_weight replaces SMOTE
#      SMOTE manufactured synthetic flood samples by interpolating between
#      real flood events. scale_pos_weight instead tells XGBoost to treat
#      each minority-class error as mathematically more costly during
#      gradient computation. No fabricated data — cleaner decision boundary.
#
#   2. elevation + elevation_risk_score added as features
#      Low-elevation cities (Bangkok 1m, Jakarta 8m) now explicitly inform
#      the model that the same rainfall has higher flood consequence there
#      than at Delhi (216m) or inland cities.
#
#   3. Threshold still tuned for F2 score (recall > precision)
#      Missing a real flood remains worse than a false alarm.

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    f1_score,
    fbeta_score,
    precision_recall_curve,
)
import xgboost as xgb
import joblib
import json
import os

os.makedirs("models", exist_ok=True)


def load_flood_data():
    X = pd.read_csv("data/processed/flood/X_flood.csv")
    y = pd.read_csv("data/processed/flood/y_flood.csv").squeeze()

    # Load raw labels to compute scale_pos_weight
    raw_y_path = "data/processed/flood/y_flood_raw.csv"
    if os.path.exists(raw_y_path):
        raw_y = pd.read_csv(raw_y_path).squeeze()
        neg = (raw_y == 0).sum()
        pos = (raw_y == 1).sum()
        scale_pos_weight = neg / pos
        print(f"scale_pos_weight computed from raw labels: {scale_pos_weight:.2f}")
    else:
        # Fallback: compute from current y (works even if SMOTE was previously applied)
        neg = (y == 0).sum()
        pos = (y == 1).sum()
        scale_pos_weight = neg / pos if pos > 0 else 1.0
        print(f"scale_pos_weight from current y: {scale_pos_weight:.2f}")

    print(f"Loaded: X={X.shape}, y={y.shape}")
    print(f"Class balance: {y.value_counts(normalize=True).round(3).to_dict()}")
    return X, y, scale_pos_weight


def train_flood_model(X: pd.DataFrame, y: pd.Series, scale_pos_weight: float):
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {X_train.shape[0]:,} | Val: {X_val.shape[0]:,}")

    model = xgb.XGBClassifier(
        n_estimators=600,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        reg_alpha=0.1,
        reg_lambda=1.0,
        # ── Key change: replaces SMOTE ─────────────────────────────────
        # Tells XGBoost: each false negative on a flood day counts
        # scale_pos_weight times more than a false positive.
        # This is mathematically equivalent to oversampling the minority
        # class by that factor, without generating synthetic data.
        scale_pos_weight=scale_pos_weight,
        # ──────────────────────────────────────────────────────────────
        eval_metric="auc",
        early_stopping_rounds=30,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=50,
    )

    print(f"\nBest iteration: {model.best_iteration}")

    # Threshold tuning for F2 (recall > precision)
    y_prob = model.predict_proba(X_val)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_val, y_prob)
    f2_scores = (5 * precisions * recalls) / (4 * precisions + recalls + 1e-8)
    best_idx = np.argmax(f2_scores)
    best_threshold = float(thresholds[best_idx])

    print(f"\nOptimal threshold (F2): {best_threshold:.3f}")
    print(
        f"  Precision: {precisions[best_idx]:.3f} | "
        f"Recall: {recalls[best_idx]:.3f} | "
        f"F2: {f2_scores[best_idx]:.3f}"
    )

    y_pred = (y_prob >= best_threshold).astype(int)

    print("\n── Validation Report ──────────────────────────────")
    print(classification_report(y_val, y_pred, target_names=["No Flood", "Flood"]))
    print(f"ROC-AUC:  {roc_auc_score(y_val, y_prob):.4f}")
    print(f"F1 Score: {f1_score(y_val, y_pred):.4f}")
    print(f"F2 Score: {fbeta_score(y_val, y_pred, beta=2):.4f}")

    cm = confusion_matrix(y_val, y_pred)
    print(f"\nConfusion Matrix:")
    print(f"  True Negatives:  {cm[0,0]:,}  |  False Positives: {cm[0,1]:,}")
    print(f"  False Negatives: {cm[1,0]:,}  |  True Positives:  {cm[1,1]:,}")
    print(f"  → False Negative rate: {cm[1,0]/(cm[1,0]+cm[1,1]+1e-8)*100:.1f}%")

    importance = pd.Series(model.feature_importances_, index=X.columns).sort_values(
        ascending=False
    )
    print(f"\nTop 10 features:")
    print(importance.head(10).round(4).to_string())

    return model, best_threshold, importance


def save_flood_model(
    model, threshold: float, importance: pd.Series, scale_pos_weight: float
):
    joblib.dump(model, "models/flood_model.pkl")

    metadata = {
        "model_type": "XGBClassifier",
        "threshold": threshold,
        "scale_pos_weight": round(scale_pos_weight, 2),
        "imbalance_strategy": "scale_pos_weight (replaces SMOTE)",
        "n_features": len(importance),
        "top_features": importance.head(10).index.tolist(),
        "feature_importance": importance.round(4).to_dict(),
        "new_features": ["elevation", "elevation_risk_score"],
    }
    with open("models/flood_model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("\n✅ Flood model saved:")
    print("   models/flood_model.pkl")
    print("   models/flood_model_metadata.json")


def run_cross_validation(X: pd.DataFrame, y: pd.Series, scale_pos_weight: float):
    print("\n── Cross-Validation (5-fold stratified) ───────────")
    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="auc",
        random_state=42,
        n_jobs=-1,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
    print(f"ROC-AUC per fold: {scores.round(4)}")
    print(f"Mean: {scores.mean():.4f} ± {scores.std():.4f}")
    return scores


if __name__ == "__main__":
    X, y, spw = load_flood_data()
    model, threshold, importance = train_flood_model(X, y, spw)
    save_flood_model(model, threshold, importance, spw)
    run_cross_validation(X, y, spw)
