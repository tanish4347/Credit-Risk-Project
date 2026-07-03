import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from feature_engineering import KEY, build_training_table, load_raw_data, save_feature_summary


RANDOM_STATE = 42


def load_engineered_data(data_dir: str = "data") -> pd.DataFrame:
    app_train, bureau, prev = load_raw_data(data_dir)
    df = build_training_table(app_train, bureau, prev)
    save_feature_summary(df)
    return df.replace([np.inf, -np.inf], np.nan)


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    if "TARGET" not in df.columns:
        raise ValueError("TARGET column is required")
    y = df["TARGET"].astype(int)
    X = df.drop(columns=["TARGET", KEY], errors="ignore")
    if "TARGET" in X.columns or KEY in X.columns:
        raise ValueError("TARGET and SK_ID_CURR must not be included in model features")
    return X.replace([np.inf, -np.inf], np.nan), y


def identify_column_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    categorical_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric_cols = [col for col in X.columns if col not in categorical_cols]
    return numeric_cols, categorical_cols


def _make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False, dtype=np.float32)


def build_preprocessor(numeric_cols, categorical_cols) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", _make_one_hot_encoder()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_cols),
            ("categorical", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
    )


def compute_scale_pos_weight(y_train) -> float:
    counts = pd.Series(y_train).value_counts()
    positives = counts.get(1, 0)
    negatives = counts.get(0, 0)
    if positives == 0:
        raise ValueError("Positive class is required to compute scale_pos_weight")
    return float(negatives / positives)


def build_model(scale_pos_weight: float) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=600,
        learning_rate=0.03,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        gamma=1,
        reg_alpha=0.5,
        reg_lambda=2.0,
        objective="binary:logistic",
        eval_metric="auc",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist",
        scale_pos_weight=scale_pos_weight,
        verbosity=0,
    )


def build_pipeline(X_train, y_train) -> Pipeline:
    numeric_cols, categorical_cols = identify_column_types(X_train)
    preprocessor = build_preprocessor(numeric_cols, categorical_cols)
    scale_pos_weight = compute_scale_pos_weight(y_train)
    model = build_model(scale_pos_weight)
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def _top_k_metrics(y_true: pd.Series, y_score: np.ndarray, fraction: float) -> tuple[float, float]:
    y_array = np.asarray(y_true).astype(int)
    k = max(1, int(np.ceil(len(y_array) * fraction)))
    top_idx = np.argsort(-y_score)[:k]
    top_true = y_array[top_idx]
    positives = y_array.sum()
    precision = float(top_true.mean()) if k > 0 else 0.0
    recall = float(top_true.sum() / positives) if positives > 0 else 0.0
    return precision, recall


def _encoded_feature_count(model: Pipeline, X_val: pd.DataFrame) -> int:
    try:
        transformed = model.named_steps["preprocessor"].transform(X_val.iloc[:1])
        return int(transformed.shape[1])
    except Exception:
        return 0


def _model_scale_pos_weight(model: Pipeline) -> float:
    xgb_model = model.named_steps["model"]
    return float(xgb_model.get_params().get("scale_pos_weight", np.nan))


def evaluate_model(model, X_val, y_val) -> dict:
    classification_threshold = 0.5
    y_score = model.predict_proba(X_val)[:, 1]
    y_pred = (y_score >= classification_threshold).astype(int)

    precision_at_5, recall_at_5 = _top_k_metrics(y_val, y_score, 0.05)
    precision_at_10, recall_at_10 = _top_k_metrics(y_val, y_score, 0.10)
    default_rate = float(pd.Series(y_val).mean())
    lift_at_5 = precision_at_5 / default_rate if default_rate > 0 else 0.0
    lift_at_10 = precision_at_10 / default_rate if default_rate > 0 else 0.0

    target_distribution = pd.Series(y_val).value_counts().sort_index().to_dict()
    majority_baseline = max(target_distribution.values()) / len(y_val)

    return {
        "accuracy": float(accuracy_score(y_val, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_val, y_pred)),
        "precision": float(precision_score(y_val, y_pred, zero_division=0)),
        "recall": float(recall_score(y_val, y_pred, zero_division=0)),
        "f1": float(f1_score(y_val, y_pred, zero_division=0)),
        "macro_f1": float(f1_score(y_val, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_val, y_pred, average="weighted", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_val, y_score)),
        "average_precision": float(average_precision_score(y_val, y_score)),
        "confusion_matrix": confusion_matrix(y_val, y_pred).tolist(),
        "classification_report": classification_report(y_val, y_pred, output_dict=True, zero_division=0),
        "majority_class_baseline_accuracy": float(majority_baseline),
        "target_distribution": {int(k): int(v) for k, v in target_distribution.items()},
        "default_rate": default_rate,
        "scale_pos_weight": _model_scale_pos_weight(model),
        "number_of_rows": int(len(y_val)),
        "number_of_raw_features_before_encoding": int(X_val.shape[1]),
        "number_of_features_after_encoding": _encoded_feature_count(model, X_val),
        "classification_threshold": classification_threshold,
        "precision_at_top_5_percent": precision_at_5,
        "recall_at_top_5_percent": recall_at_5,
        "lift_at_top_5_percent": float(lift_at_5),
        "precision_at_top_10_percent": precision_at_10,
        "recall_at_top_10_percent": recall_at_10,
        "lift_at_top_10_percent": float(lift_at_10),
        "top_decile_default_rate": precision_at_10,
    }


def _to_builtin(value: Any) -> Any:
    if isinstance(value, dict):
        return {_to_builtin(k): _to_builtin(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_builtin(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_builtin(item) for item in value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def save_metrics(metrics: dict, json_path: str, txt_path: str) -> None:
    json_output = Path(json_path)
    txt_output = Path(txt_path)
    json_output.parent.mkdir(parents=True, exist_ok=True)
    txt_output.parent.mkdir(parents=True, exist_ok=True)

    clean_metrics = _to_builtin(metrics)
    json_output.write_text(json.dumps(clean_metrics, indent=2), encoding="utf-8")

    cm = clean_metrics["confusion_matrix"]
    lines = [
        "Credit Risk XGBoost Metrics",
        "",
        f"Dataset rows: {clean_metrics['number_of_rows']}",
        f"Raw features before encoding: {clean_metrics['number_of_raw_features_before_encoding']}",
        f"Encoded features: {clean_metrics['number_of_features_after_encoding']}",
        f"Default rate: {clean_metrics['default_rate']:.6f}",
        f"Majority baseline accuracy: {clean_metrics['majority_class_baseline_accuracy']:.6f}",
        f"XGBoost Accuracy: {clean_metrics['accuracy']:.6f}",
        f"Balanced Accuracy: {clean_metrics['balanced_accuracy']:.6f}",
        f"Precision: {clean_metrics['precision']:.6f}",
        f"Recall: {clean_metrics['recall']:.6f}",
        f"F1: {clean_metrics['f1']:.6f}",
        f"Macro F1: {clean_metrics['macro_f1']:.6f}",
        f"Weighted F1: {clean_metrics['weighted_f1']:.6f}",
        f"ROC-AUC: {clean_metrics['roc_auc']:.6f}",
        f"PR-AUC: {clean_metrics['average_precision']:.6f}",
        f"Precision at top 5 percent: {clean_metrics['precision_at_top_5_percent']:.6f}",
        f"Recall at top 5 percent: {clean_metrics['recall_at_top_5_percent']:.6f}",
        f"Lift at top 5 percent: {clean_metrics['lift_at_top_5_percent']:.6f}",
        f"Precision at top 10 percent: {clean_metrics['precision_at_top_10_percent']:.6f}",
        f"Recall at top 10 percent: {clean_metrics['recall_at_top_10_percent']:.6f}",
        f"Lift at top 10 percent: {clean_metrics['lift_at_top_10_percent']:.6f}",
        f"Top-decile default rate: {clean_metrics['top_decile_default_rate']:.6f}",
        "Confusion Matrix:",
        f"{cm[0]}",
        f"{cm[1]}",
    ]
    txt_output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_validation_predictions(
    model: Pipeline,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    sk_ids: pd.Series,
    output_path: str,
) -> pd.DataFrame:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    y_score = model.predict_proba(X_val)[:, 1]
    predictions = pd.DataFrame(
        {
            KEY: sk_ids.to_numpy(),
            "y_true": y_val.to_numpy(),
            "y_pred_proba": y_score,
            "y_pred": (y_score >= 0.5).astype(int),
        }
    )
    predictions["risk_rank"] = predictions["y_pred_proba"].rank(method="first", ascending=False).astype(int)
    predictions = predictions.sort_values("risk_rank").reset_index(drop=True)
    predictions.to_csv(output, index=False)
    return predictions


def _strip_transformer_prefix(feature_name: str) -> str:
    return feature_name.split("__", 1)[1] if "__" in feature_name else feature_name


def _get_feature_names(model: Pipeline) -> list[str]:
    preprocessor = model.named_steps["preprocessor"]
    try:
        return [_strip_transformer_prefix(name) for name in preprocessor.get_feature_names_out()]
    except Exception:
        feature_names: list[str] = []
        for _, _, cols in preprocessor.transformers_:
            if cols == "drop" or cols is None:
                continue
            feature_names.extend(list(cols))
        return feature_names


def save_feature_importance(model, output_path: str) -> pd.DataFrame:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    xgb_model = model.named_steps["model"]
    importances = np.asarray(xgb_model.feature_importances_)
    feature_names = _get_feature_names(model)

    if len(feature_names) != len(importances):
        feature_names = [f"feature_{i}" for i in range(len(importances))]

    importance_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    importance_df.to_csv(output, index=False)
    return importance_df


def run_training(data_dir: str = "data") -> dict:
    reports_dir = Path("reports")
    models_dir = Path("models")
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    df = load_engineered_data(data_dir)
    X, y = split_features_target(df)
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    model = build_pipeline(X_train, y_train)
    model.fit(X_train, y_train)

    metrics = evaluate_model(model, X_val, y_val)
    full_distribution = y.value_counts().sort_index().to_dict()
    validation_distribution = metrics["target_distribution"]
    validation_default_rate = metrics["default_rate"]
    metrics.update(
        {
            "number_of_rows": int(len(df)),
            "number_of_training_rows": int(len(y_train)),
            "number_of_validation_rows": int(len(y_val)),
            "number_of_raw_features_before_encoding": int(X.shape[1]),
            "validation_target_distribution": {
                int(k): int(v) for k, v in validation_distribution.items()
            },
            "validation_default_rate": float(validation_default_rate),
            "target_distribution": {int(k): int(v) for k, v in full_distribution.items()},
            "default_rate": float(y.mean()),
            "majority_class_baseline_accuracy": float(max(full_distribution.values()) / len(y)),
        }
    )

    save_metrics(metrics, reports_dir / "metrics.json", reports_dir / "metrics.txt")
    save_validation_predictions(
        model,
        X_val,
        y_val,
        df.loc[X_val.index, KEY],
        reports_dir / "validation_predictions.csv",
    )
    joblib.dump(model, models_dir / "xgb_credit_risk_model.joblib")
    save_feature_importance(model, reports_dir / "feature_importance.csv")

    return metrics
