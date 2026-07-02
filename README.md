# DTA301 - Group 1 - Report 4

## Project Overview

This project is part of the DTA301 Data Analysis course. The research topic is:

**Battery Consumption Prediction for Surveillance Drones in Smart City**

The objective of this report is to develop, evaluate, and compare two machine learning regression models for predicting drone energy consumption based on operational flight characteristics.

The models implemented are:

- Linear Regression (Baseline Model)
- Random Forest Regression (Comparison Model)

The dataset used in this project is derived from the CMU DJI Matrice 100 Flight Dataset and was preprocessed into a flight-level dataset, where each row represents a single flight.

---

## Dataset

### Input Dataset

Location:

```text
data/cleaned_flight_summary.xlsx
```

### Dataset Summary

- Total Flights: **207**
- Total Features: **9**
- Target Variable: `total_energy_wh`

### Selected Features

The following features were selected based on the findings from Report 2 (EDA):

- `flight_duration_s`
- `altitude`
- `payload`
- `avg_wind_speed`

### Target Variable

- `total_energy_wh`

This variable represents the total energy consumption of a drone flight measured in Watt-hours (Wh).

---

## Model Development Workflow

Both models follow the same experimental workflow to ensure a fair comparison.

```text
Load Dataset
    ↓
Feature Selection
    ↓
Train/Test Split (80/20)
    ↓
Model Training
    ↓
Performance Evaluation
    ↓
5-Fold Cross Validation
```

### Train/Test Split

- Training Set: 80%
- Testing Set: 20%
- Random State: 42

### Machine Learning Models

#### Baseline Model

- Linear Regression

StandardScaler is applied before model training.

#### Comparison Model

- Random Forest Regression

Feature scaling is not required because Random Forest is a tree-based algorithm.

---

## Evaluation Metrics

Both models are evaluated using the same metrics:

- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error)
- MAPE (Mean Absolute Percentage Error)
- R² Score (Coefficient of Determination)

Additionally, **5-Fold Cross Validation** is performed to evaluate model stability and generalization performance.

---

## Installation

### Create Virtual Environment

```bash
python -m venv .venv
```

### Activate Environment (Windows)

```bash
.venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Run the Project

### Linear Regression (Baseline)

```bash
python notebooks/03_baseline_model.py
```

This script:

- Loads the cleaned dataset
- Trains the Linear Regression model
- Evaluates model performance
- Performs 5-Fold Cross Validation
- Displays regression coefficients

---

### Random Forest Regression (Comparison)

```bash
python notebooks/04_random_forest_model.py
```

This script:

- Loads the cleaned dataset
- Trains the Random Forest model
- Evaluates model performance
- Performs 5-Fold Cross Validation
- Displays feature importance

---

### Analyst Visualizations

```bash
python notebooks/Report3_analyst.py
```

This script generates:

- `plot6_actual_vs_predicted.png`
- `plot7_residual_plot.png`
- `plot8_feature_coefficients.png`

---

## Experimental Results

### Linear Regression

| Metric | Train | Test |
|--------|------:|-----:|
| RMSE | 2.3874 | 2.7452 |
| MAE | 1.6696 | 1.9420 |
| MAPE (%) | 80.9204 | 150.0568 |
| R² | 0.8477 | 0.8565 |

**5-Fold Cross Validation**

| Metric | Value |
|--------|------:|
| Mean RMSE | 2.5842 |
| RMSE Std | 1.0458 |
| Mean R² | 0.7953 |
| R² Std | 0.0569 |

---

### Random Forest Regression

| Metric | Train | Test |
|--------|------:|-----:|
| RMSE | 0.8363 | 1.9504 |
| MAE | 0.5601 | 1.2992 |
| MAPE (%) | 8.0859 | 20.8925 |
| R² | 0.9813 | 0.9276 |

**5-Fold Cross Validation**

| Metric | Value |
|--------|------:|
| Mean RMSE | 3.0947 |
| RMSE Std | 1.8980 |
| Mean R² | 0.7266 |
| R² Std | 0.1444 |

---

## Feature Importance Comparison

### Linear Regression

| Feature | Coefficient |
|--------|------------:|
| Flight Duration | 4.0697 |
| Payload | 1.7794 |
| Altitude | 1.1298 |
| Average Wind Speed | 1.0044 |

### Random Forest

| Feature | Importance |
|--------|-----------:|
| Flight Duration | 0.6062 |
| Altitude | 0.1662 |
| Average Wind Speed | 0.1634 |
| Payload | 0.0642 |

Both models identify **Flight Duration** as the most influential feature affecting drone energy consumption.

---

## Model Comparison

| Metric | Linear Regression | Random Forest | Better |
|--------|------------------:|--------------:|:------:|
| Test RMSE | 2.7452 | **1.9504** | Random Forest |
| Test MAE | 1.9420 | **1.2992** | Random Forest |
| Test MAPE | 150.0568 | **20.8925** | Random Forest |
| Test R² | 0.8565 | **0.9276** | Random Forest |
| CV Mean R² | **0.7953** | 0.7266 | Linear Regression |
| CV Std R² | **0.0569** | 0.1444 | Linear Regression |

The Random Forest model achieved higher predictive accuracy on the held-out test dataset, while the Linear Regression model demonstrated more stable performance across five-fold cross validation.

---

## Project Structure

```text
DTA301_Group1_RBL_Report4
│
├── data/
│   └── cleaned_flight_summary.xlsx
│
├── notebooks/
│   ├── 03_baseline_model.py
│   ├── 04_random_forest_model.py
│   └── Report3_analyst.py
│
├── output/
│   ├── plot6_actual_vs_predicted.png
│   ├── plot7_residual_plot.png
│   └── plot8_feature_coefficients.png
│
├── requirements.txt
└── README.md
```

---

## Conclusion

Two machine learning regression models were developed and evaluated using the same dataset, feature set, train-test split, and evaluation methodology.

The **Linear Regression** model provides a simple and highly interpretable baseline, achieving a Test R² of **0.8565** with stable cross-validation performance.

The **Random Forest Regression** model achieved superior predictive performance on the held-out test dataset, improving Test R² to **0.9276** while reducing RMSE, MAE, and MAPE compared with the baseline model.

Cross-validation results indicate that the Random Forest model exhibits greater variability across different data splits, whereas the Linear Regression model demonstrates more consistent generalization on this relatively small dataset.

Overall, the experimental results suggest that **Random Forest Regression offers higher prediction accuracy**, while **Linear Regression provides greater interpretability and model stability**. Both models successfully capture the relationship between operational flight characteristics and drone energy consumption, with **Flight Duration** consistently identified as the most influential predictive feature.

These findings provide a solid foundation for future work involving model optimization, hyperparameter tuning, or the evaluation of additional machine learning algorithms.