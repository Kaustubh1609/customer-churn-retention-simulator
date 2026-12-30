# Customer Churn Prediction & Retention Simulator

An end-to-end machine learning app that predicts telecom customer churn, explains **why** a customer is at risk using **SHAP**, and calculates whether offering a retention discount generates positive expected ROI.

**Live App:** https://customer-churn-retention-simulator-egwxavgxaql9pwxrwuqi9h.streamlit.app/

## Problem Statement
Acquiring a new customer is more expensive than keeping an existing one—yet giving discounts to every customer wastes budget on people who would have stayed anyway. This project predicts churn probability and optimizes the decision threshold using business economics.

## Dataset
- **IBM Telco Customer Churn** (7,043 customers, 21 columns)
- Fixed hidden blank strings in `TotalCharges` (brand-new customers with `tenure = 0`)
- Stratified 80/20 train-test split (`1,409` test customers, `374` churners)

## Model Progression
| Model | PR-AUC | ROC-AUC | Recall (0.50) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| Logistic Regression (Baseline) | 0.634 | 0.842 | 0.559 | Raw features, `ColumnTransformer` pipeline |
| Random Forest (FE) | ~0.65 | — | — | +5 engineered domain features |
| Logistic Regression (FE) | ~0.66 | — | — | +5 engineered domain features |
| **LightGBM (FE) — Final** | **~0.66** | — | 0.524 | Selected for final app + SHAP |

*Key finding:* Domain feature engineering (`num_services`, `avg_monthly_spend`, `charge_diff`, `is_new_customer`, `fiber_no_support`) produced a larger PR-AUC gain than switching algorithms.

## Business Impact & Threshold Optimization
Illustrative assumptions: **₹6,000** customer value saved, **₹500** offer cost, **35%** offer save rate.

| Strategy | Customers Targeted | Churners Caught | False Alarms | Recall | Precision | Expected Net Profit (₹) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Target Nobody | 0 | 0 | 0 | 0.0% | 0.0% | ₹0 |
| Target Everyone | 1,409 | 374 | 1,035 | 100.0% | 26.5% | ₹80,900 |
| Model @ Default 0.50 | 295 | 196 | 99 | 52.4% | 66.4% | ₹2,64,100 |
| **Model @ Optimal 0.22** | **633** | **318** | **315** | **85.0%** | **50.2%** | **₹3,51,300** |

Tuning the threshold from `0.50` to `0.22` increased expected net profit by **₹87,200 (+33%)** over the default threshold and **4.3×** over targeting everyone.

## Explainability (SHAP)
[shap_summary.png]

My custom engineered feature **`charge_diff`** (current monthly bill vs. historical average) ranked **#4** among all churn drivers, behind `Contract_Month-to-month`, `tenure`, and `OnlineSecurity_No`.

## Tech Stack
`Python` · `pandas` · `scikit-learn` · `LightGBM` · `SHAP` · `joblib` · `Streamlit` · `Matplotlib`
