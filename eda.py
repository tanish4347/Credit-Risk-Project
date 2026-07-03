from pathlib import Path

import pandas as pd

from feature_engineering import KEY, load_raw_data


REPORTS_DIR = Path("reports")


def _missing_report(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "dataset": dataset_name,
            "column": df.columns,
            "dtype": df.dtypes.astype(str).values,
            "missing_count": df.isna().sum().values,
            "missing_pct": (df.isna().mean() * 100).round(4).values,
        }
    ).sort_values(["missing_pct", "missing_count"], ascending=False)


def _categorical_cardinality(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    categorical = df.select_dtypes(include=["object", "category"])
    return pd.DataFrame(
        {
            "dataset": dataset_name,
            "column": categorical.columns,
            "unique_count": [categorical[col].nunique(dropna=True) for col in categorical.columns],
        }
    ).sort_values("unique_count", ascending=False)


def _markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_None_"

    display = df.copy()
    display = display.fillna("")
    columns = list(display.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in display.iterrows():
        values = [str(row[col]).replace("|", "/") for col in columns]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _numeric_stats(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    available = [col for col in columns if col in df.columns]
    if not available:
        return pd.DataFrame()
    stats = df[available].describe().T
    return stats[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]].round(4).reset_index(
        names="column"
    )


def create_eda_report(data_dir: str = "data") -> dict:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    app_train, bureau, prev = load_raw_data(data_dir)

    missing = pd.concat(
        [
            _missing_report(app_train, "application_train"),
            _missing_report(bureau, "bureau"),
            _missing_report(prev, "previous_application"),
        ],
        ignore_index=True,
    )
    missing.to_csv(REPORTS_DIR / "missing_values.csv", index=False)

    cardinality = pd.concat(
        [
            _categorical_cardinality(app_train, "application_train"),
            _categorical_cardinality(bureau, "bureau"),
            _categorical_cardinality(prev, "previous_application"),
        ],
        ignore_index=True,
    )
    cardinality.to_csv(REPORTS_DIR / "categorical_cardinality.csv", index=False)

    target_counts = app_train["TARGET"].value_counts().sort_index()
    default_rate = app_train["TARGET"].mean()
    majority_baseline = target_counts.max() / len(app_train)

    app_ids = set(app_train[KEY])
    bureau_customer_ids = set(bureau[KEY]) if KEY in bureau.columns else set()
    prev_customer_ids = set(prev[KEY]) if KEY in prev.columns else set()
    bureau_coverage = len(app_ids.intersection(bureau_customer_ids)) / len(app_ids)
    prev_coverage = len(app_ids.intersection(prev_customer_ids)) / len(app_ids)
    avg_bureau_records = bureau.groupby(KEY).size().mean() if KEY in bureau.columns else 0
    avg_prev_records = prev.groupby(KEY).size().mean() if KEY in prev.columns else 0

    high_cardinality = cardinality[cardinality["unique_count"] >= 20].copy()

    basic_numeric_columns = [
        "AMT_INCOME_TOTAL",
        "AMT_CREDIT",
        "AMT_ANNUITY",
        "AMT_GOODS_PRICE",
        "DAYS_BIRTH",
        "DAYS_EMPLOYED",
    ]

    lines = [
        "# EDA Summary",
        "",
        "## Dataset Shapes",
        "",
        f"- application_train shape: {app_train.shape}",
        f"- bureau shape: {bureau.shape}",
        f"- previous_application shape: {prev.shape}",
        "",
        "## Target Distribution",
        "",
        _markdown_table(
            target_counts.rename_axis("TARGET").reset_index(name="count").assign(
                percentage=lambda x: (x["count"] / len(app_train) * 100).round(4)
            )
        ),
        "",
        f"- Default rate: {default_rate:.4%}",
        f"- Majority-class baseline accuracy: {majority_baseline:.4%}",
        "",
        "## Relationship Coverage",
        "",
        f"- application_train customers found in bureau.csv: {bureau_coverage:.4%}",
        f"- application_train customers found in previous_application.csv: {prev_coverage:.4%}",
        f"- Average bureau records per customer with bureau history: {avg_bureau_records:.4f}",
        f"- Average previous applications per customer with previous-application history: {avg_prev_records:.4f}",
        "",
        "## Top 25 Missing Columns",
        "",
        "### application_train",
        "",
        _markdown_table(
            missing[missing["dataset"] == "application_train"]
            .head(25)[["column", "missing_count", "missing_pct"]]
            .reset_index(drop=True)
        ),
        "",
        "### bureau",
        "",
        _markdown_table(
            missing[missing["dataset"] == "bureau"]
            .head(25)[["column", "missing_count", "missing_pct"]]
            .reset_index(drop=True)
        ),
        "",
        "### previous_application",
        "",
        _markdown_table(
            missing[missing["dataset"] == "previous_application"]
            .head(25)[["column", "missing_count", "missing_pct"]]
            .reset_index(drop=True)
        ),
        "",
        "## Categorical Cardinality",
        "",
        "### High-cardinality categorical columns",
        "",
        _markdown_table(high_cardinality[["dataset", "column", "unique_count"]].reset_index(drop=True)),
        "",
        "### Unique categories per object column",
        "",
        _markdown_table(cardinality[["dataset", "column", "unique_count"]].reset_index(drop=True)),
        "",
        "## Basic Numeric Stats",
        "",
        _markdown_table(_numeric_stats(app_train, basic_numeric_columns)),
        "",
        "## Notes",
        "",
        "- This is an imbalanced classification problem because only a small share of clients have TARGET = 1, so a model can look accurate by mostly predicting non-default.",
        "- Relational credit-history features from bureau.csv and previous_application.csv add behavior over time, including prior loan counts, debt levels, approval patterns, and repayment risk signals that are not visible from the current application form alone.",
        "- ROC-AUC evaluates ranking quality across thresholds, while PR-AUC is especially useful when the positive class is rare. Both are more informative than raw accuracy for default-risk screening.",
        "",
    ]

    (REPORTS_DIR / "eda_summary.md").write_text("\n".join(lines), encoding="utf-8")

    return {
        "application_train_shape": app_train.shape,
        "bureau_shape": bureau.shape,
        "previous_application_shape": prev.shape,
        "target_distribution": target_counts.to_dict(),
        "default_rate": default_rate,
        "majority_class_baseline_accuracy": majority_baseline,
        "bureau_coverage": bureau_coverage,
        "previous_application_coverage": prev_coverage,
    }


if __name__ == "__main__":
    summary = create_eda_report()
    print("EDA reports saved to reports/")
    print(f"application_train shape: {summary['application_train_shape']}")
    print(f"bureau shape: {summary['bureau_shape']}")
    print(f"previous_application shape: {summary['previous_application_shape']}")
    print(f"Default rate: {summary['default_rate']:.4%}")
