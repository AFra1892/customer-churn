# Customer Churn Prediction
\
An end-to-end machine learning project that predicts which customers are likely to cancel their subscription, using the Telco Customer Churn dataset. The goal is not just to build an accurate classifier, but to identify at-risk customers early enough for a business to proactively intervene with retention offers.

## Problem Statement

Customer churn — when a customer stops using a company's product or service — is one of the most costly challenges facing subscription-based businesses, as acquiring a new customer typically costs significantly more than retaining an existing one. This project builds a machine learning model that predicts which customers are likely to churn based on their demographic information, account details, service usage patterns, and billing history. By identifying at-risk customers before they leave, the business can proactively intervene with targeted retention strategies such as personalized offers, improved customer support, or loyalty incentives — ultimately reducing revenue loss and improving customer lifetime value. Beyond prediction accuracy, this project also focuses on interpretability, uncovering the key factors that drive churn so stakeholders can translate model insights into actionable business decisions.

## Dataset

- **Source:** Telco Customer Churn dataset (`tcc.csv`)
- **Size:** 7,043 customers, 21 original columns
- **Target variable:** `Churn` (Yes/No)

## Exploratory Data Analysis (EDA)

### Target Variable Distribution

Before building any models, it's important to understand the structure, distribution, and quality of the data. The first step was examining the class balance of the target variable.

```python
churn_counts = df['Churn'].value_counts()
churn_percentages = df['Churn'].value_counts(normalize=True) * 100
```

**Finding:** The dataset shows a class imbalance, with **73.46% of customers not churning** and **26.54% churning** (5,174 vs 1,869 customers). Because of this imbalance, accuracy alone is a misleading metric — a model that always predicts "No Churn" would already achieve ~73% accuracy while being completely useless for identifying at-risk customers. This informed the choice of evaluation metrics (precision, recall, F1, ROC-AUC) and modeling techniques (class weighting) used later in this project.

### Key Churn Drivers

Out of 16 categorical features explored, the following 5 showed the strongest relationship with churn:

**1. Contract Type** — Customers on **month-to-month contracts churn at ~43%**, compared to ~11% for one-year contracts and under ~3% for two-year contracts. This is the single strongest predictor in the dataset — customers with no long-term commitment have far less friction to leave, while longer contracts effectively lock in customers.

**2. Internet Service Type** — Customers with **Fiber optic internet churn at ~42%**, notably higher than DSL (~19%) or customers with no internet service (~7%). This is somewhat counterintuitive, since Fiber is typically the premium option, and may point to pricing or reliability issues worth investigating further.

**3. Payment Method** — Customers paying via **Electronic check churn at ~45%**, substantially higher than automatic payment methods like bank transfer (~17%) or credit card (~15%). Automatic payment methods likely correlate with more stable, passive customers, while manual payment may correlate with more price-sensitive or disengaged customers.

**4. Tech Support** — Customers **without Tech Support churn at ~42%**, compared to ~15% for those who have it. This suggests proactive support plays a meaningful role in retention.

**5. Online Security** — Customers **without Online Security churn at ~42%**, compared to ~15% for those who have it, reinforcing the pattern that value-added services correlate with stronger customer engagement and retention.

### Summary of Findings

Across all 5 features, a consistent theme emerges: **churn is driven by lack of commitment and lack of engagement.** Customers with flexible, low-commitment plans (month-to-month contracts, manual payments) and those without value-added services (Tech Support, Online Security) are consistently more likely to churn. These findings directly informed the feature engineering step below.

## Feature Engineering

Building on the EDA patterns above, the following features were engineered:

### Data Cleaning
- **TotalCharges** — originally stored as a string with blank values for customers with zero tenure; converted to numeric, with missing values imputed as `MonthlyCharges × tenure`.
- **customerID** — dropped, as a unique identifier with no predictive value.

### Engineered Features

| Feature | Description | Motivation |
|---|---|---|
| `TenureBucket` | Categorizes tenure into 0-1, 1-2, 2-4, and 4+ year groups | Churn risk drops sharply as tenure increases; bucketing helps models learn this non-linear relationship |
| `NumServices` | Count of value-added services subscribed to (Online Security, Backup, Device Protection, Tech Support, Streaming TV/Movies) | Consolidates 6 features into a single "engagement" signal |
| `ChargePerTenure` | Total charges divided by tenure | Flags customers paying disproportionately high amounts relative to tenure, a possible price-sensitivity signal |
| `IsManualPayment` | Binary flag for Electronic Check as payment method | Highest-churn payment method identified in EDA |
| `IsMonthToMonth` | Binary flag for month-to-month contracts | Strongest churn predictor from EDA |

All remaining categorical variables were one-hot encoded (`drop_first=True` to avoid multicollinearity). The target variable was mapped from Yes/No to 1/0.

**Result:** the dataset grew from **21 columns to 38 columns** (7,043 rows unchanged) after feature engineering and encoding.

## Modeling

### Train/Test Split

The data was split into training (80%) and test (20%) sets using **stratified sampling**, preserving the ~73.5/26.5 churn ratio in both sets:

- Training set: 5,634 customers (26.54% churn)
- Test set: 1,409 customers (26.54% churn)

### Baseline: Logistic Regression

Logistic Regression was used as the baseline model due to its simplicity and interpretability. Numerical features (`tenure`, `MonthlyCharges`, `TotalCharges`, `ChargePerTenure`) were standardized using `StandardScaler`, fit only on the training set to avoid data leakage. `class_weight='balanced'` was used to address the class imbalance instead of oversampling.

| | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| No Churn | 0.90 | 0.71 | 0.80 | 1,035 |
| **Churn** | **0.50** | **0.79** | **0.61** | **374** |

- **Accuracy:** 0.73
- **ROC-AUC:** 0.842

### Random Forest & XGBoost

Two additional models were trained for comparison, both using their own class-imbalance handling (`class_weight='balanced'` for Random Forest, `scale_pos_weight` for XGBoost).

**Random Forest**

| | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| No Churn | 0.83 | 0.90 | 0.86 | 1,035 |
| **Churn** | **0.63** | **0.48** | **0.54** | **374** |

- **Accuracy:** 0.79 | **ROC-AUC:** 0.825

**XGBoost**

| | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| No Churn | 0.85 | 0.83 | 0.84 | 1,035 |
| **Churn** | **0.56** | **0.61** | **0.58** | **374** |

- **Accuracy:** 0.77 | **ROC-AUC:** 0.812

### Model Comparison

| Model | Recall (Churn) | Precision (Churn) | F1 (Churn) | ROC-AUC |
|---|---|---|---|---|
| **Logistic Regression** | **0.791** | 0.499 | 0.612 | **0.842** |
| Random Forest | 0.476 | **0.627** | 0.541 | 0.825 |
| XGBoost | 0.610 | 0.560 | 0.584 | 0.812 |

### Model Selection

Given the project's priority on **Recall** (missing an actual churner is more costly to the business than a false alarm — see [Evaluation Strategy](#evaluation-strategy) below), **Logistic Regression was selected as the final model**, despite being the simplest of the three. It achieved the highest Recall (79.1%) and ROC-AUC (0.842) of all three models tested, meaning it catches the largest share of actual churners while still maintaining a reasonable overall ranking ability.

This is a deliberately honest result rather than a foregone conclusion: Random Forest and XGBoost achieved higher accuracy and (in Random Forest's case) higher precision, but both caught meaningfully fewer actual churners — Random Forest identified less than half of them (47.6% recall). This is a good illustration of why **accuracy is the wrong metric to optimize for in an imbalanced, business-driven problem** — a simpler, well-calibrated model outperformed more complex ensembles on the metric that actually matters here.

## Evaluation Strategy

For churn prediction, there are two types of mistakes:

| Error type | What it means | Business cost |
|---|---|---|
| **False Negative** (missed churner) | Model predicts "won't churn" but customer actually churns | Customer is lost with no chance to intervene — the more expensive mistake |
| **False Positive** (false alarm) | Model predicts "will churn" but customer stays | A retention offer is spent on someone who didn't need it — a cheaper mistake |

Because missing a churner is the costlier error, **Recall** was treated as the primary metric for model selection. Precision, F1-score, and ROC-AUC were still reported throughout for full transparency and to catch any unintended tradeoffs (e.g., a model that "cheats" its way to high recall by flagging almost everyone as a churner).

## Repository Structure

```
customer-churn-prediction/
├── README.md
├── notebooks/
│   └── churn_analysis.ipynb
├── images/
│   ├── class_distribution.png
│   ├── churn_rate_by_contract.png
│   ├── churn_rate_by_internet_service.png
│   ├── churn_rate_by_payment_method.png
│   ├── churn_rate_by_tech_support.png
│   ├── churn_rate_by_online_security.png
│   ├── baseline_confusion_matrix.png
│   └── feature_importance.png
├── data/
│   └── tcc.csv
└── requirements.txt
```

## Tech Stack

- **Language:** Python 3.10
- **Data manipulation:** pandas, numpy
- **Visualization:** matplotlib, seaborn
- **Modeling:** scikit-learn (Logistic Regression, Random Forest), XGBoost

## Next Steps

The following extensions are planned to further strengthen the project's interpretability and real-world applicability:

- [ ] **Threshold tuning** — adjust the classification threshold below the default 0.5 to further optimize for Recall, with the precision/recall tradeoff quantified explicitly.
- [ ] **SHAP interpretability** — global and per-customer explanations of individual predictions, going beyond model-level feature importance.
- [ ] **Business impact analysis** — translating model performance into estimated retention-cost savings.
- [ ] **Deployment** — an interactive Streamlit app for real-time churn prediction on new customer data.

## Key Takeaway

The strongest churn signals in this dataset are **contract flexibility** (month-to-month vs. long-term) and **service engagement** (Tech Support, Online Security). These findings, combined with a Recall-focused evaluation strategy, resulted in a model that correctly identifies ~79% of customers who are actually going to churn — giving a business a meaningful head start on retention efforts.
