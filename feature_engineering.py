from pathlib import Path

import numpy as np
import pandas as pd


KEY = "SK_ID_CURR"


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    result = numerator.astype(float).divide(denominator.replace(0, np.nan).astype(float))
    return result.replace([np.inf, -np.inf], np.nan)


def _count_status(
    df: pd.DataFrame,
    group_key: str,
    column: str,
    status: str,
) -> pd.Series:
    normalized = df[column].fillna("").astype(str).str.strip().str.lower()
    return normalized.eq(status.lower()).groupby(df[group_key]).sum()


def _clean_inf(df: pd.DataFrame) -> pd.DataFrame:
    return df.replace([np.inf, -np.inf], np.nan)


def load_raw_data(data_dir: str = "data") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data_path = Path(data_dir)
    app_train = pd.read_csv(data_path / "application_train.csv")
    bureau = pd.read_csv(data_path / "bureau.csv")
    prev = pd.read_csv(data_path / "previous_application.csv")
    return app_train, bureau, prev


def aggregate_bureau_features(bureau: pd.DataFrame) -> pd.DataFrame:
    if KEY not in bureau.columns:
        raise ValueError(f"{KEY} is required in bureau data")

    group = bureau.groupby(KEY, sort=False)
    features = pd.DataFrame(index=group.size().index)
    features["bureau_loan_count"] = group.size()

    if "CREDIT_ACTIVE" in bureau.columns:
        status_counts = {
            "bureau_active_loan_count": "Active",
            "bureau_closed_loan_count": "Closed",
            "bureau_bad_debt_loan_count": "Bad debt",
            "bureau_sold_loan_count": "Sold",
        }
        for feature_name, status in status_counts.items():
            features[feature_name] = _count_status(bureau, KEY, "CREDIT_ACTIVE", status)

    if "CREDIT_TYPE" in bureau.columns:
        features["bureau_credit_type_count"] = group["CREDIT_TYPE"].nunique(dropna=True)

    if "CREDIT_CURRENCY" in bureau.columns:
        features["bureau_currency_count"] = group["CREDIT_CURRENCY"].nunique(dropna=True)

    agg_specs: dict[str, pd.NamedAgg] = {}
    numeric_aggs = {
        "AMT_CREDIT_SUM": [
            ("bureau_total_credit_sum", "sum"),
            ("bureau_mean_credit_sum", "mean"),
            ("bureau_max_credit_sum", "max"),
        ],
        "AMT_CREDIT_SUM_DEBT": [
            ("bureau_total_debt_sum", "sum"),
            ("bureau_mean_debt_sum", "mean"),
            ("bureau_max_debt_sum", "max"),
        ],
        "AMT_CREDIT_SUM_OVERDUE": [
            ("bureau_total_overdue_sum", "sum"),
            ("bureau_max_overdue", "max"),
        ],
        "DAYS_CREDIT": [
            ("bureau_mean_days_credit", "mean"),
            ("bureau_min_days_credit", "min"),
            ("bureau_max_days_credit", "max"),
        ],
        "DAYS_CREDIT_ENDDATE": [
            ("bureau_mean_days_credit_enddate", "mean"),
        ],
        "DAYS_CREDIT_UPDATE": [
            ("bureau_mean_days_credit_update", "mean"),
        ],
        "AMT_CREDIT_SUM_LIMIT": [
            ("bureau_total_credit_limit", "sum"),
            ("bureau_mean_credit_limit", "mean"),
        ],
        "AMT_CREDIT_MAX_OVERDUE": [
            ("bureau_mean_max_overdue_amount", "mean"),
            ("bureau_max_max_overdue_amount", "max"),
        ],
        "CREDIT_DAY_OVERDUE": [
            ("bureau_mean_credit_day_overdue", "mean"),
            ("bureau_max_credit_day_overdue", "max"),
        ],
        "CNT_CREDIT_PROLONG": [
            ("bureau_total_credit_prolonged", "sum"),
            ("bureau_mean_credit_prolonged", "mean"),
        ],
        "AMT_ANNUITY": [
            ("bureau_mean_annuity", "mean"),
            ("bureau_max_annuity", "max"),
        ],
    }

    for column, specs in numeric_aggs.items():
        if column in bureau.columns:
            for feature_name, func in specs:
                agg_specs[feature_name] = pd.NamedAgg(column=column, aggfunc=func)

    if agg_specs:
        features = features.join(group.agg(**agg_specs))

    if {"bureau_total_debt_sum", "bureau_total_credit_sum"}.issubset(features.columns):
        features["bureau_debt_credit_ratio"] = _safe_divide(
            features["bureau_total_debt_sum"], features["bureau_total_credit_sum"]
        )

    if {"bureau_total_overdue_sum", "bureau_total_credit_sum"}.issubset(features.columns):
        features["bureau_overdue_credit_ratio"] = _safe_divide(
            features["bureau_total_overdue_sum"], features["bureau_total_credit_sum"]
        )

    if {"bureau_active_loan_count", "bureau_loan_count"}.issubset(features.columns):
        features["bureau_active_ratio"] = _safe_divide(
            features["bureau_active_loan_count"], features["bureau_loan_count"]
        )

    return _clean_inf(features.reset_index())


def aggregate_previous_application_features(prev: pd.DataFrame) -> pd.DataFrame:
    if KEY not in prev.columns:
        raise ValueError(f"{KEY} is required in previous application data")

    group = prev.groupby(KEY, sort=False)
    features = pd.DataFrame(index=group.size().index)
    features["prev_application_count"] = group.size()

    if "NAME_CONTRACT_STATUS" in prev.columns:
        status_counts = {
            "prev_approved_count": "Approved",
            "prev_refused_count": "Refused",
            "prev_canceled_count": "Canceled",
            "prev_unused_offer_count": "Unused offer",
        }
        for feature_name, status in status_counts.items():
            features[feature_name] = _count_status(prev, KEY, "NAME_CONTRACT_STATUS", status)

        if "prev_approved_count" in features.columns:
            features["prev_approval_rate"] = _safe_divide(
                features["prev_approved_count"], features["prev_application_count"]
            )
        if "prev_refused_count" in features.columns:
            features["prev_refusal_rate"] = _safe_divide(
                features["prev_refused_count"], features["prev_application_count"]
            )

    agg_specs: dict[str, pd.NamedAgg] = {}
    numeric_aggs = {
        "AMT_CREDIT": [
            ("prev_mean_credit_amount", "mean"),
            ("prev_max_credit_amount", "max"),
        ],
        "AMT_ANNUITY": [
            ("prev_mean_annuity", "mean"),
            ("prev_max_annuity", "max"),
        ],
        "AMT_APPLICATION": [
            ("prev_mean_application_amount", "mean"),
        ],
        "AMT_DOWN_PAYMENT": [
            ("prev_mean_down_payment", "mean"),
        ],
        "AMT_GOODS_PRICE": [
            ("prev_mean_goods_price", "mean"),
        ],
        "DAYS_DECISION": [
            ("prev_mean_days_decision", "mean"),
            ("prev_min_days_decision", "min"),
            ("prev_max_days_decision", "max"),
        ],
        "CNT_PAYMENT": [
            ("prev_mean_term", "mean"),
            ("prev_max_term", "max"),
        ],
        "RATE_DOWN_PAYMENT": [
            ("prev_mean_rate_down_payment", "mean"),
        ],
    }

    for column, specs in numeric_aggs.items():
        if column in prev.columns:
            for feature_name, func in specs:
                agg_specs[feature_name] = pd.NamedAgg(column=column, aggfunc=func)

    if agg_specs:
        features = features.join(group.agg(**agg_specs))

    if {"AMT_CREDIT", "AMT_APPLICATION"}.issubset(prev.columns):
        ratio = _safe_divide(prev["AMT_CREDIT"], prev["AMT_APPLICATION"])
        features["prev_credit_to_application_ratio"] = ratio.groupby(prev[KEY]).mean()

    if {"AMT_DOWN_PAYMENT", "AMT_CREDIT"}.issubset(prev.columns):
        ratio = _safe_divide(prev["AMT_DOWN_PAYMENT"], prev["AMT_CREDIT"])
        features["prev_down_payment_ratio"] = ratio.groupby(prev[KEY]).mean()

    if {"AMT_ANNUITY", "CNT_PAYMENT", "AMT_CREDIT"}.issubset(prev.columns):
        interest_proxy = _safe_divide(prev["AMT_ANNUITY"] * prev["CNT_PAYMENT"], prev["AMT_CREDIT"]) - 1
        features["prev_mean_interest_proxy"] = interest_proxy.groupby(prev[KEY]).mean()
    elif "RATE_INTEREST_PRIMARY" in prev.columns:
        features["prev_mean_interest_proxy"] = group["RATE_INTEREST_PRIMARY"].mean()

    unique_features = {
        "NAME_CONTRACT_TYPE": "prev_unique_contract_types",
        "NAME_PAYMENT_TYPE": "prev_unique_payment_types",
        "NAME_CLIENT_TYPE": "prev_unique_client_types",
    }
    for column, feature_name in unique_features.items():
        if column in prev.columns:
            features[feature_name] = group[column].nunique(dropna=True)

    return _clean_inf(features.reset_index())


def build_training_table(
    app_train: pd.DataFrame,
    bureau: pd.DataFrame,
    prev: pd.DataFrame,
) -> pd.DataFrame:
    required = {KEY, "TARGET"}
    missing = required.difference(app_train.columns)
    if missing:
        raise ValueError(f"application_train is missing required columns: {sorted(missing)}")

    base = app_train.copy()
    bureau_features = aggregate_bureau_features(bureau)
    prev_features = aggregate_previous_application_features(prev)

    bureau_cols = [col for col in bureau_features.columns if col != KEY]
    prev_cols = [col for col in prev_features.columns if col != KEY]

    merged = base.merge(bureau_features, on=KEY, how="left", validate="one_to_one")
    merged = merged.merge(prev_features, on=KEY, how="left", validate="one_to_one")
    merged = _clean_inf(merged)

    relational_cols = bureau_cols + prev_cols
    if relational_cols:
        merged[relational_cols] = merged[relational_cols].fillna(0)

    if merged[KEY].duplicated().any():
        raise ValueError("Final training table contains duplicate SK_ID_CURR values")

    return merged


def save_feature_summary(df: pd.DataFrame, path: str = "reports/feature_summary.csv") -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    summary = pd.DataFrame(
        {
            "column": df.columns,
            "dtype": df.dtypes.astype(str).values,
            "missing_count": df.isna().sum().values,
            "missing_pct": (df.isna().mean() * 100).round(4).values,
            "unique_count": df.nunique(dropna=True).values,
        }
    )

    numeric = df.select_dtypes(include=[np.number])
    numeric_stats = pd.DataFrame(index=df.columns)
    if not numeric.empty:
        stats = numeric.agg(["mean", "std", "min", "max"]).T
        numeric_stats = numeric_stats.join(stats)

    summary = summary.merge(
        numeric_stats.reset_index().rename(columns={"index": "column"}),
        on="column",
        how="left",
    )
    summary.to_csv(output_path, index=False)
