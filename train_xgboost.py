import argparse
from pathlib import Path

import pandas as pd

from credit_risk_xgb import run_training


def _format_pct(value: float) -> str:
    return f"{value:.4%}"


def print_metrics(metrics: dict) -> None:
    cm = metrics["confusion_matrix"]
    print(f"Dataset rows: {metrics['number_of_rows']}")
    print(f"Raw features before encoding: {metrics['number_of_raw_features_before_encoding']}")
    print(f"Encoded features: {metrics['number_of_features_after_encoding']}")
    print(f"Default rate: {_format_pct(metrics['default_rate'])}")
    print(f"Majority baseline accuracy: {_format_pct(metrics['majority_class_baseline_accuracy'])}")
    print(f"XGBoost Accuracy: {_format_pct(metrics['accuracy'])}")
    print(f"Balanced Accuracy: {_format_pct(metrics['balanced_accuracy'])}")
    print(f"Precision: {_format_pct(metrics['precision'])}")
    print(f"Recall: {_format_pct(metrics['recall'])}")
    print(f"F1: {_format_pct(metrics['f1'])}")
    print(f"Macro F1: {_format_pct(metrics['macro_f1'])}")
    print(f"ROC-AUC: {metrics['roc_auc']:.6f}")
    print(f"PR-AUC: {metrics['average_precision']:.6f}")
    print(f"Precision at top 5 percent: {_format_pct(metrics['precision_at_top_5_percent'])}")
    print(f"Recall at top 5 percent: {_format_pct(metrics['recall_at_top_5_percent'])}")
    print(f"Lift at top 5 percent: {metrics['lift_at_top_5_percent']:.6f}")
    print(f"Precision at top 10 percent: {_format_pct(metrics['precision_at_top_10_percent'])}")
    print(f"Recall at top 10 percent: {_format_pct(metrics['recall_at_top_10_percent'])}")
    print(f"Lift at top 10 percent: {metrics['lift_at_top_10_percent']:.6f}")
    print(f"Top-decile default rate: {_format_pct(metrics['top_decile_default_rate'])}")
    print("Confusion Matrix:")
    print(cm[0])
    print(cm[1])


def print_top_features(path: str = "reports/feature_importance.csv", top_n: int = 25) -> None:
    feature_path = Path(path)
    if not feature_path.exists():
        return

    importance = pd.read_csv(feature_path).head(top_n)
    print(f"Top {min(top_n, len(importance))} Features:")
    for _, row in importance.iterrows():
        print(f"{row['feature']}: {row['importance']:.6f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an XGBoost credit-risk model.")
    parser.add_argument("--data-dir", default="data", help="Directory containing Home Credit CSV files.")
    args = parser.parse_args()

    metrics = run_training(args.data_dir)
    print_metrics(metrics)
    print()
    print_top_features()
    print()
    print("Saved reports/metrics.json")
    print("Saved reports/metrics.txt")
    print("Saved reports/validation_predictions.csv")
    print("Saved reports/feature_importance.csv")
    print("Saved models/xgb_credit_risk_model.joblib")


if __name__ == "__main__":
    main()
