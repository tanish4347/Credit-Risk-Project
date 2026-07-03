# Credit Risk Prediction with Relational Feature Engineering and XGBoost

## Problem Statement

This project predicts the `TARGET` column in the Home Credit Default Risk dataset. A value of `1` means the client had repayment difficulty, while `0` means the client did not.

Because defaults are rare compared with non-defaults, this is an imbalanced binary classification problem. Accuracy alone can be misleading, so the project reports ROC-AUC, PR-AUC, recall, precision, F1, macro F1, balanced accuracy, and the confusion matrix.

## Dataset Files Used

Only three Home Credit files are used:

- `data/application_train.csv`
- `data/bureau.csv`
- `data/previous_application.csv`

`application_train.csv` is the main training table. `bureau.csv` and `previous_application.csv` are aggregated to customer-level features using `SK_ID_CURR` and merged into the main table.

## Relational Data Structure

- `application_train.csv`: one row per current loan application, including `TARGET`.
- `bureau.csv`: historical credit bureau records, with multiple rows possible per `SK_ID_CURR`.
- `previous_application.csv`: previous Home Credit applications, with multiple rows possible per `SK_ID_CURR`.

The final model table keeps one row per `SK_ID_CURR`.

## Why Relational Tables Help

The application form gives useful current-client information, but credit risk is strongly connected to historical borrowing behavior. Bureau and previous-application records add signals such as prior loan counts, active debt, overdue amounts, previous approval and refusal rates, credit-to-application ratios, and repayment-term patterns.

These features help the model learn customer behavior over time instead of relying only on the current application snapshot.

## Feature Engineering Summary

`feature_engineering.py` creates customer-level aggregates from:

- `bureau.csv`: loan counts, active/closed loan counts, credit type counts, total and mean credit amounts, total debt, overdue amounts, credit timing features, debt-to-credit ratios, overdue-to-credit ratios, and active-loan ratios.
- `previous_application.csv`: application counts, approval/refusal/cancel counts, approval and refusal rates, prior credit amounts, annuity values, application amounts, down payments, goods prices, decision timing, term length, interest proxy, ratio features, and categorical uniqueness counts.

Missing relational features are filled with `0` after merging because missing history means no matching historical records were found.

## Preprocessing Summary

The modeling pipeline uses a scikit-learn `ColumnTransformer`:

- Numeric columns: median imputation.
- Categorical columns: most-frequent imputation and one-hot encoding.

`TARGET` and `SK_ID_CURR` are removed from model features to avoid leakage and identifier learning.

## Model Summary

The project trains an `XGBClassifier` with:

- 600 trees
- learning rate of 0.03
- max depth of 4
- histogram tree method
- regularization
- `scale_pos_weight` computed from the training split

The train/validation split uses `test_size=0.2`, `random_state=42`, and stratification by `TARGET`.

## Evaluation Metrics

The training run reports:

- Accuracy
- Balanced accuracy
- Precision
- Recall
- F1
- Macro F1
- Weighted F1
- ROC-AUC
- PR-AUC / average precision
- Confusion matrix
- Majority-class baseline accuracy
- Target distribution
- Top-risk ranking metrics at the top 5 percent and top 10 percent
- Feature importance

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run EDA:

```bash
python eda.py
```

Train the model:

```bash
python train_xgboost.py --data-dir data
```

Run tests:

```bash
pytest -q
```

## Expected Outputs

- `reports/eda_summary.md`
- `reports/missing_values.csv`
- `reports/categorical_cardinality.csv`
- `reports/feature_summary.csv`
- `reports/metrics.json`
- `reports/metrics.txt`
- `reports/feature_importance.csv`
- `models/xgb_credit_risk_model.joblib`

## Limitations

- Only 3 of the Home Credit relational files are used.
- More performance may come from `installments_payments.csv`, `credit_card_balance.csv`, `bureau_balance.csv`, and `POS_CASH_balance.csv`.
- No Optuna tuning yet.
- No SHAP explainability yet.

## Future Improvements

- Add more relational tables.
- Add Optuna hyperparameter tuning.
- Add SHAP explainability.
- Add threshold tuning.
- Add Kaggle submission generation using `application_test.csv`.
