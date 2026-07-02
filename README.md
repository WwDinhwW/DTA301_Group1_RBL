# DTA301 - Group 1 - Report 4

## Project Overview

This project is part of the DTA301 Data Analysis course. The research topic is:

**Battery Consumption Prediction for Surveillance Drones in Smart City**

The objective of this project is to develop, evaluate, and compare two machine learning regression models for predicting drone battery energy consumption based on operational flight characteristics.

Two regression models are implemented:

- Linear Regression (Baseline Model)
- Random Forest Regression (Comparison Model)

The dataset is derived from the **CMU DJI Matrice 100 Flight Dataset** and was preprocessed into a flight-level dataset, where each row represents one completed drone flight.

---

# Dataset

## Input Dataset

```text
data/cleaned_flight_summary.xlsx
```

## Dataset Summary

| Item | Value |
|------|------|
| Total Flights | 207 |
| Total Features | 9 |
| Target Variable | total_energy_wh |

## Selected Features

The following features were selected based on the Exploratory Data Analysis (Report 2):

- `flight_duration_s`
- `altitude`
- `payload`
- `avg_wind_speed`

## Target Variable

`total_energy_wh`

Total energy consumed during a flight (Wh).

---

# Model Development Workflow

Both models follow the same workflow to ensure a fair comparison.

```text
Load Dataset
      ↓
Feature Selection
      ↓
Train/Test Split (80/20)
      ↓
Model Training
      ↓
Prediction
      ↓
Performance Evaluation
      ↓
5-Fold Cross Validation
      ↓
Model Comparison
```

---

# Experimental Setup

## Train/Test Split

- Training Set: 80%
- Testing Set: 20%
- Random State: 42

Using the same random state ensures both models are trained and evaluated on identical data partitions.

---

## Linear Regression

- StandardScaler applied
- LinearRegression (Scikit-Learn)

Feature scaling is required because Linear Regression is sensitive to differences in feature magnitude.

---

## Random Forest Regression

- RandomForestRegressor (Scikit-Learn)
- No feature scaling required

Tree-based algorithms split data based on feature thresholds and therefore do not require normalization or standardization.

---

# Hyperparameter Tuning

Random Forest was optimized using GridSearchCV.

The following parameter grid was evaluated:

| Parameter | Values |
|------------|----------------|
| n_estimators | 50, 100, 200 |
| max_depth | None, 5, 10, 15 |
| min_samples_split | 2, 5, 10 |
| min_samples_leaf | 1, 2, 4 |

Best hyperparameters:

```python
{
    'max_depth': 10,
    'min_samples_leaf': 1,
    'min_samples_split': 2,
    'n_estimators': 50
}
```

GridSearch evaluated **108 parameter combinations** using **5-Fold Cross Validation**.

---

# Evaluation Metrics

Both models were evaluated using:

- RMSE
- MAE
- MAPE
- R² Score

Additionally,

- 5-Fold Cross Validation
- Paired t-test
- Wilcoxon Signed-Rank Test
- 95% Confidence Interval

were performed for model comparison.

---

# Installation

```bash
python -m venv .venv
```

Windows

```bash
.venv\Scripts\activate
```

Install packages

```bash
pip install -r requirements.txt
```

---

# Running the Project

## 1. Baseline Linear Regression (Report 3)

```bash
python notebooks/03_baseline_model.py
```

This script:

- Loads the cleaned dataset
- Applies StandardScaler
- Trains the Linear Regression model
- Evaluates Train/Test performance
- Performs 5-Fold Cross Validation
- Displays standardized feature coefficients

---

## 2. Random Forest Baseline

```bash
python notebooks/04_random_forest_model.py
```

This script:

- Trains a baseline Random Forest model
- Evaluates Train/Test performance
- Performs 5-Fold Cross Validation
- Displays feature importance

---

## 3. Full Model Comparison (Report 4)

```bash
python notebooks/04_rf_compare_lr.py
```

This script performs the complete Report 4 experiment, including:

- Random Forest baseline training
- Hyperparameter tuning using GridSearchCV
- Comparison with the Linear Regression baseline
- Statistical validation
  - Paired t-test
  - Wilcoxon Signed-Rank Test
  - 95% Confidence Intervals
- Error analysis
- Generation of comparison figures

---

## 4. Visualization (Report 3)

```bash
python notebooks/Report3_analyst.py
```

Generates:

- plot6_actual_vs_predicted.png
- plot7_residual_plot.png
- plot8_feature_coefficients.png

---
# Output Files

Running the comparison script generates the following figures:

| Figure | Description |
|---------|-------------|
| plot6_actual_vs_predicted.png | Linear Regression prediction performance |
| plot7_residual_plot.png | Linear Regression residual analysis |
| plot8_feature_coefficients.png | Linear Regression coefficients |
| plot9_rf_actual_vs_predicted.png | Random Forest prediction performance |
| plot10_rf_residual_plot.png | Random Forest residual analysis |
| plot11_rf_feature_importance.png | Random Forest feature importance |
| plot12_model_comparison.png | Linear Regression vs Random Forest comparison |
---

# Results Summary

## Linear Regression

### Test Performance

| Metric | Value |
|--------|------:|
| RMSE | 2.7452 |
| MAE | 1.9420 |
| MAPE | 150.0568 % |
| R² | 0.8565 |

### Cross Validation

| Metric | Value |
|--------|------:|
| Mean RMSE | 2.5842 |
| RMSE Std | 1.0458 |
| Mean R² | 0.7953 |
| R² Std | 0.0569 |

---

## Random Forest (Default)

### Test Performance

| Metric | Value |
|--------|------:|
| RMSE | 1.9504 |
| MAE | 1.2992 |
| MAPE | 20.8925 % |
| R² | 0.9276 |

---

## Random Forest (Tuned)

### Best Hyperparameters

- max_depth = 10
- min_samples_leaf = 1
- min_samples_split = 2
- n_estimators = 50

### Test Performance

| Metric | Value |
|--------|------:|
| RMSE | 1.9277 |
| MAE | 1.3241 |
| MAPE | 27.6665 % |
| R² | 0.9293 |

### Cross Validation

| Metric | Value |
|--------|------:|
| Mean RMSE | 3.1599 |
| RMSE Std | 1.8822 |
| Mean R² | 0.7132 |
| R² Std | 0.1435 |

---

# Statistical Validation

## Paired t-test

| Statistic | Value |
|-----------|------:|
| t-statistic | -1.3609 |
| p-value | 0.2452 |

No statistically significant difference was detected between the cross-validation RMSE values of Linear Regression and Random Forest (p > 0.05).

---

## Wilcoxon Signed-Rank Test

| Statistic | Value |
|-----------|------:|
| Statistic | 0.0000 |
| p-value | 0.0625 |

Similarly, the Wilcoxon test did not detect a statistically significant difference.

---

## 95% Confidence Interval

| Model | RMSE 95% CI |
|--------|----------------|
| Linear Regression | [1.1323, 4.0360] |
| Random Forest | [0.5471, 5.7728] |

The confidence intervals overlap, indicating that the observed performance difference should be interpreted cautiously given the relatively small dataset.

---

# Feature Importance

## Linear Regression

1. Flight Duration
2. Payload
3. Altitude
4. Average Wind Speed

---

## Random Forest

1. Flight Duration
2. Altitude
3. Average Wind Speed
4. Payload

Both models consistently identify **Flight Duration** as the most influential predictor of battery consumption.

---

# Project Structure

```text
DTA301_Group1_RBL_Report4
│
├── data/
│   └── cleaned_flight_summary.xlsx
│
├── notebooks/
│   ├── 03_baseline_model.py
│   ├── 04_random_forest_model.py
│   ├── 04_rf_compare_lr.py
│   └── Report3_analyst.py
│
├── output/
│   ├── plot6_actual_vs_predicted.png
│   ├── plot7_residual_plot.png
│   ├── plot8_feature_coefficients.png
│   ├── plot9_rf_actual_vs_predicted.png
│   ├── plot10_rf_residual_plot.png
│   ├── plot11_rf_feature_importance.png
│   └── plot12_model_comparison.png
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

# Conclusion

This project successfully developed and compared two machine learning models for predicting drone battery energy consumption.

The Linear Regression model established a strong and interpretable baseline, achieving a Test R² score of **0.8565** with stable cross-validation performance. Its simplicity and consistent generalization make it a reliable benchmark for comparison.

The Random Forest model substantially improved predictive accuracy on the held-out test dataset. After hyperparameter tuning using GridSearchCV, the model achieved a Test RMSE of **1.9277 Wh**, a Test MAE of **1.3241 Wh**, and a Test R² score of **0.9293**, outperforming the baseline Linear Regression across all primary prediction metrics.

Cross-validation results indicate that Random Forest exhibits greater variability across different data splits than Linear Regression. Statistical tests (paired t-test and Wilcoxon signed-rank test) did not identify a statistically significant difference between the two models at the 5% significance level, which is likely influenced by the relatively small dataset size and limited number of cross-validation folds.

Both models consistently identified **Flight Duration** as the most influential operational factor affecting battery consumption, supporting the findings obtained during the exploratory data analysis.

Overall, Random Forest Regression provides the highest prediction accuracy for this dataset, while Linear Regression offers greater interpretability and more stable generalization performance. Together, the two models provide complementary insights into the relationship between operational flight characteristics and drone battery consumption.