# ============================================================
# DTA301 - Report 4: Random Forest Model + Comparison with LR
# Person: Le Vuong Dinh - Model Developer + Data Analyst
# Covers: US-VD-01 -> US-VD-08
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score
)
import os
import time

# ── CONFIG ──────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(BASE_DIR, '..', 'data', 'cleaned_flight_summary.xlsx')
OUTPUT_DIR = os.path.join(BASE_DIR, '..', 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11})
sns.set_theme(style='whitegrid')

# ── LR RESULTS FROM REPORT 3 (hardcoded reference — do not change) ──
# These come directly from Group1_Report3.docx, Section 5 & 7.
LR_TEST_RMSE      = 2.7452
LR_TEST_MAE       = 1.9420
LR_TEST_R2        = 0.8565
LR_TRAIN_R2       = 0.8477
LR_CV_RMSE_FOLDS  = np.array([2.2323, 1.8970, 1.8282, 4.6415, 2.3219])
LR_CV_R2_FOLDS    = np.array([0.7287, 0.8850, 0.8328, 0.7499, 0.7801])

print("=" * 60)
print("REFERENCE — Linear Regression results (Report 3)")
print("=" * 60)
print(f"Test RMSE = {LR_TEST_RMSE}, Test R2 = {LR_TEST_R2}")
print(f"CV RMSE folds = {LR_CV_RMSE_FOLDS}")

# ============================================================
# STEP 1 — LOAD & PREPARE DATA (identical to Report 3)
# ============================================================
print("\n" + "=" * 60)
print("STEP 1 — LOAD & PREPARE DATA")
print("=" * 60)

df = pd.read_excel(DATA_PATH)

# Drop the 2 NaN altitude rows — SAME decision as Report 3 Step 3
# (not imputed, because original values were invalid strings)
df = df.dropna(subset=['altitude']).reset_index(drop=True)
print(f"Rows after dropping NaN altitude: {len(df)}  (expected: 207)")

features = ['flight_duration_s', 'altitude', 'payload', 'avg_wind_speed']
target   = 'total_energy_wh'

X = df[features]
y = df[target]

# IDENTICAL split as Report 3 — same random_state=42, same test_size=0.2
# This guarantees the 42 test flights are the SAME flights used for LR,
# making the model comparison fair.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train: {len(X_train)} flights | Test: {len(X_test)} flights")
print("NOTE: No StandardScaler applied — Random Forest is a tree-based")
print("      model and does not require feature scaling.")

# ============================================================
# STEP 2 — TRAIN RANDOM FOREST BASELINE (default params)
# US-VD-01
# ============================================================
print("\n" + "=" * 60)
print("STEP 2 — RANDOM FOREST BASELINE (default hyperparameters)")
print("=" * 60)

rf_default = RandomForestRegressor(random_state=42)
rf_default.fit(X_train, y_train)

yp_train_def = rf_default.predict(X_train)
yp_test_def  = rf_default.predict(X_test)

train_rmse_def = mean_squared_error(y_train, yp_train_def) ** 0.5
test_rmse_def  = mean_squared_error(y_test,  yp_test_def)  ** 0.5
train_mae_def  = mean_absolute_error(y_train, yp_train_def)
test_mae_def   = mean_absolute_error(y_test,  yp_test_def)
train_mape_def = mean_absolute_percentage_error(y_train, yp_train_def) * 100
test_mape_def  = mean_absolute_percentage_error(y_test,  yp_test_def)  * 100
train_r2_def   = r2_score(y_train, yp_train_def)
test_r2_def    = r2_score(y_test,  yp_test_def)

results_default = pd.DataFrame({
    'Dataset': ['Train', 'Test'],
    'RMSE':    [train_rmse_def, test_rmse_def],
    'MAE':     [train_mae_def,  test_mae_def],
    'MAPE(%)': [train_mape_def, test_mape_def],
    'R2':      [train_r2_def,   test_r2_def],
})
print("\n=== RF Default — Train/Test Results ===")
print(results_default.round(4))

# 5-fold CV — SAME cv=5 call style as Report 3's LR script, on the
# same (X, y) in the same row order, so fold partitions line up
# 1-to-1 with the LR folds for the paired statistical tests later.
rf_cv_estimator = RandomForestRegressor(random_state=42)
cv_rmse_default = -cross_val_score(
    rf_cv_estimator, X, y, cv=5, scoring='neg_root_mean_squared_error'
)
cv_r2_default = cross_val_score(rf_cv_estimator, X, y, cv=5, scoring='r2')

print("\n=== RF Default — 5-Fold Cross-Validation ===")
print(f"Fold RMSE: {cv_rmse_default.round(4)}")
print(f"Mean RMSE: {cv_rmse_default.mean():.4f} +/- {cv_rmse_default.std():.4f}")
print(f"Fold R2  : {cv_r2_default.round(4)}")
print(f"Mean R2  : {cv_r2_default.mean():.4f} +/- {cv_r2_default.std():.4f}")

# ============================================================
# STEP 3 — HYPERPARAMETER TUNING (GridSearchCV)
# US-VD-02
# ============================================================
print("\n" + "=" * 60)
print("STEP 3 — HYPERPARAMETER TUNING (GridSearchCV)")
print("=" * 60)
print("This may take 30-90 seconds depending on your machine...")

param_grid = {
    'n_estimators':      [50, 100, 200],
    'max_depth':         [None, 5, 10, 15],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf':  [1, 2, 4],
}

t0 = time.time()
grid_search = GridSearchCV(
    RandomForestRegressor(random_state=42),
    param_grid,
    cv=5,
    scoring='neg_root_mean_squared_error',
    n_jobs=-1
)
grid_search.fit(X_train, y_train)
elapsed = time.time() - t0

print(f"\nGridSearchCV completed in {elapsed:.1f} seconds")
print(f"Total combinations tested: "
      f"{len(param_grid['n_estimators']) * len(param_grid['max_depth']) * len(param_grid['min_samples_split']) * len(param_grid['min_samples_leaf'])}")
print(f"Best params: {grid_search.best_params_}")
print(f"Best CV RMSE (on train folds): {-grid_search.best_score_:.4f}")

rf_tuned = grid_search.best_estimator_

yp_train_tuned = rf_tuned.predict(X_train)
yp_test_tuned  = rf_tuned.predict(X_test)

train_rmse_tuned = mean_squared_error(y_train, yp_train_tuned) ** 0.5
test_rmse_tuned  = mean_squared_error(y_test,  yp_test_tuned)  ** 0.5
train_mae_tuned  = mean_absolute_error(y_train, yp_train_tuned)
test_mae_tuned   = mean_absolute_error(y_test,  yp_test_tuned)
train_mape_tuned = mean_absolute_percentage_error(y_train, yp_train_tuned) * 100
test_mape_tuned  = mean_absolute_percentage_error(y_test,  yp_test_tuned)  * 100
train_r2_tuned   = r2_score(y_train, yp_train_tuned)
test_r2_tuned    = r2_score(y_test,  yp_test_tuned)

results_tuned = pd.DataFrame({
    'Dataset': ['Train', 'Test'],
    'RMSE':    [train_rmse_tuned, test_rmse_tuned],
    'MAE':     [train_mae_tuned,  test_mae_tuned],
    'MAPE(%)': [train_mape_tuned, test_mape_tuned],
    'R2':      [train_r2_tuned,   test_r2_tuned],
})
print("\n=== RF Tuned — Train/Test Results ===")
print(results_tuned.round(4))

# 5-fold CV on the tuned hyperparameters, fresh estimator each fold
rf_tuned_cv_estimator = RandomForestRegressor(
    **grid_search.best_params_, random_state=42
)
cv_rmse_tuned = -cross_val_score(
    rf_tuned_cv_estimator, X, y, cv=5, scoring='neg_root_mean_squared_error'
)
cv_r2_tuned = cross_val_score(rf_tuned_cv_estimator, X, y, cv=5, scoring='r2')

print("\n=== RF Tuned — 5-Fold Cross-Validation ===")
print(f"Fold RMSE: {cv_rmse_tuned.round(4)}")
print(f"Mean RMSE: {cv_rmse_tuned.mean():.4f} +/- {cv_rmse_tuned.std():.4f}")
print(f"Fold R2  : {cv_r2_tuned.round(4)}")
print(f"Mean R2  : {cv_r2_tuned.mean():.4f} +/- {cv_r2_tuned.std():.4f}")

print(f"\n>>> Default vs Tuned improvement: "
      f"{(1 - test_rmse_tuned/test_rmse_def)*100:.2f}% RMSE change on test set")

# ============================================================
# STEP 4 — STATISTICAL VALIDATION
# US-VD-03
# ============================================================
print("\n" + "=" * 60)
print("STEP 4 — STATISTICAL VALIDATION")
print("=" * 60)

# Paired t-test on the 5 CV fold RMSE scores (LR vs RF tuned).
# Paired because both models were evaluated on the SAME 5 folds
# (same X, y, same cv=5, no shuffling -> identical partitions).
t_stat, t_pvalue = stats.ttest_rel(LR_CV_RMSE_FOLDS, cv_rmse_tuned)
print(f"\nPaired t-test (LR folds vs RF-tuned folds):")
print(f"  t-statistic = {t_stat:.4f}")
print(f"  p-value     = {t_pvalue:.4f}")
if t_pvalue < 0.05:
    print("  -> Statistically significant difference (p < 0.05)")
else:
    print("  -> NOT statistically significant (p >= 0.05)")
    print("  -> Not enough evidence that RF's CV RMSE differs from LR's")

# Wilcoxon signed-rank test — non-parametric alternative, more
# appropriate here since n=5 folds is too small to safely assume
# a normal distribution of differences.
w_stat, w_pvalue = stats.wilcoxon(LR_CV_RMSE_FOLDS, cv_rmse_tuned)
print(f"\nWilcoxon signed-rank test (LR folds vs RF-tuned folds):")
print(f"  statistic = {w_stat:.4f}")
print(f"  p-value   = {w_pvalue:.4f}")
if w_pvalue < 0.05:
    print("  -> Statistically significant difference (p < 0.05)")
else:
    print("  -> NOT statistically significant (p >= 0.05)")

print("\n  LIMITATION: n=5 folds is a very small sample. Both tests")
print("  have low statistical power here — report this limitation")
print("  explicitly in Section 5 of the template.")

# 95% Confidence Interval for Test RMSE, built from the 5 CV fold
# RMSE values using the t-distribution (df = n-1 = 4).
def ci_95(fold_scores):
    n = len(fold_scores)
    mean = fold_scores.mean()
    se = fold_scores.std(ddof=1) / np.sqrt(n)
    t_crit = stats.t.ppf(0.975, df=n - 1)
    return mean - t_crit * se, mean + t_crit * se

lr_ci = ci_95(LR_CV_RMSE_FOLDS)
rf_ci = ci_95(cv_rmse_tuned)

print(f"\n95% CI for RMSE (from 5-fold CV, t-distribution, df=4):")
print(f"  LR : [{lr_ci[0]:.4f}, {lr_ci[1]:.4f}]  Wh")
print(f"  RF : [{rf_ci[0]:.4f}, {rf_ci[1]:.4f}]  Wh")
overlap = not (rf_ci[1] < lr_ci[0] or lr_ci[1] < rf_ci[0])
print(f"  -> Intervals {'OVERLAP' if overlap else 'DO NOT OVERLAP'}")

# ============================================================
# STEP 5 — ERROR ANALYSIS
# US-VD-04
# ============================================================
print("\n" + "=" * 60)
print("STEP 5 — ERROR ANALYSIS (RF Tuned, Test Set)")
print("=" * 60)

residuals_rf = y_test.values - yp_test_tuned

error_df = df.loc[X_test.index].copy()
error_df['actual_wh']    = y_test.values
error_df['predicted_wh'] = yp_test_tuned
error_df['residual']     = residuals_rf
error_df['abs_residual'] = np.abs(residuals_rf)

worst5 = error_df.sort_values('abs_residual', ascending=False).head(5)
cols_to_show = ['flight', 'actual_wh', 'predicted_wh', 'residual',
                 'payload', 'altitude', 'flight_duration_s']

print("\nTop 5 worst-predicted flights (Random Forest, tuned):")
print(worst5[cols_to_show].round(3).to_string(index=False))

print(f"\nResidual summary (RF tuned, test set):")
print(f"  Mean residual = {residuals_rf.mean():.4f} Wh")
print(f"  Std  residual = {residuals_rf.std():.4f} Wh")
print(f"  Max |residual| = {np.abs(residuals_rf).max():.4f} Wh")

# ============================================================
# STEP 6 — PLOT 9: RF Actual vs Predicted
# US-VD-05
# ============================================================
print("\n" + "=" * 60)
print("STEP 6 — GENERATING PLOTS")
print("=" * 60)

max_err_idx = int(np.argmax(np.abs(residuals_rf)))

fig, ax = plt.subplots(figsize=(8, 7))
ax.scatter(
    y_test, yp_test_tuned,
    alpha=0.7, color='#2e8b57', s=55,
    edgecolors='white', linewidth=0.6, zorder=3,
    label='Test flights (n=42)'
)
all_vals = np.concatenate([y_test.values, yp_test_tuned])
lims = [all_vals.min() - 1, all_vals.max() + 1]
ax.plot(lims, lims, 'r--', linewidth=1.5, alpha=0.8,
        label='Perfect prediction (y = x)')

ax.scatter(
    y_test.values[max_err_idx], yp_test_tuned[max_err_idx],
    color='tomato', s=100, zorder=4,
    edgecolors='darkred', linewidth=1.2
)
ax.annotate(
    f'Largest error\n({abs(residuals_rf[max_err_idx]):.1f} Wh)',
    xy=(y_test.values[max_err_idx], yp_test_tuned[max_err_idx]),
    xytext=(y_test.values[max_err_idx] + 1.5, yp_test_tuned[max_err_idx] - 3.5),
    fontsize=9, color='darkred',
    arrowprops=dict(arrowstyle='->', color='darkred', lw=1)
)

ax.set_xlim(lims)
ax.set_ylim(lims)
ax.set_xlabel('Actual Energy Consumption (Wh)', fontsize=12)
ax.set_ylabel('Predicted Energy Consumption (Wh)', fontsize=12)
ax.set_title('Actual vs Predicted — Random Forest (Tuned)',
             fontsize=13, fontweight='bold', pad=14)

metrics_text = (
    f'Test R²   = {test_r2_tuned:.4f}\n'
    f'Test RMSE = {test_rmse_tuned:.4f} Wh\n'
    f'Test MAE  = {test_mae_tuned:.4f} Wh\n'
    f'n_test = 42'
)
ax.text(0.04, 0.97, metrics_text, transform=ax.transAxes, fontsize=9.5,
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='#EAF3DE',
                  alpha=0.85, edgecolor='#8FBF6E'))
ax.legend(loc='lower right', fontsize=10)
plt.tight_layout()

path9 = os.path.join(OUTPUT_DIR, 'plot9_rf_actual_vs_predicted.png')
plt.savefig(path9, dpi=150, bbox_inches='tight')
plt.show()
print(f"  Saved: {path9}")

# ============================================================
# PLOT 10: RF Residual Plot
# US-VD-06
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

ax1 = axes[0]
ax1.scatter(yp_test_tuned, residuals_rf,
            alpha=0.7, color='#2e8b57', s=55,
            edgecolors='white', linewidth=0.6, zorder=3)
ax1.axhline(0, color='red', linestyle='--', linewidth=1.5,
            label='Zero residual line')
ax1.axhspan(-test_rmse_tuned, test_rmse_tuned, alpha=0.08, color='#2e8b57',
            label=f'±RMSE band (±{test_rmse_tuned:.2f} Wh)')
large_res = np.abs(residuals_rf) > 5
if large_res.sum() > 0:
    ax1.scatter(yp_test_tuned[large_res], residuals_rf[large_res],
                color='tomato', s=80, zorder=4,
                edgecolors='darkred', linewidth=1,
                label=f'|Residual| > 5 Wh (n={large_res.sum()})')
ax1.set_xlabel('Predicted Energy Consumption (Wh)', fontsize=11)
ax1.set_ylabel('Residual  (Actual − Predicted, Wh)', fontsize=11)
ax1.set_title('Residual vs Predicted Values', fontsize=12, fontweight='bold')
ax1.legend(fontsize=9)
ax1.text(0.04, 0.96,
         f'Mean residual = {residuals_rf.mean():.4f} Wh\n'
         f'Std  residual = {residuals_rf.std():.4f} Wh',
         transform=ax1.transAxes, fontsize=9, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='#EAF3DE',
                   alpha=0.85, edgecolor='#8FBF6E'))

ax2 = axes[1]
ax2.hist(residuals_rf, bins=15, color='#2e8b57',
         edgecolor='white', alpha=0.85, density=True)
mu, std = residuals_rf.mean(), residuals_rf.std()
x_range = np.linspace(residuals_rf.min() - 1, residuals_rf.max() + 1, 200)
ax2.plot(x_range, stats.norm.pdf(x_range, mu, std), 'r-', linewidth=2,
         label=f'Normal fit (μ={mu:.2f}, σ={std:.2f})')
ax2.axvline(0, color='gray', linestyle='--', linewidth=1, alpha=0.7)
ax2.set_xlabel('Residual Value (Wh)', fontsize=11)
ax2.set_ylabel('Density', fontsize=11)
ax2.set_title('Residual Distribution', fontsize=12, fontweight='bold')
ax2.legend(fontsize=9)

plt.suptitle('Residual Analysis — Random Forest (Tuned)',
             fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()

path10 = os.path.join(OUTPUT_DIR, 'plot10_rf_residual_plot.png')
plt.savefig(path10, dpi=150, bbox_inches='tight')
plt.show()
print(f"  Saved: {path10}")

# ============================================================
# PLOT 11: RF Feature Importance
# US-VD-07
# ============================================================
feature_labels = [
    'Flight Duration (s)', 'Altitude (m)', 'Payload (g)', 'Avg Wind Speed (m/s)'
]
lr_coefficients = [4.0697, 1.1298, 1.7794, 1.0044]  # from Report 3, Section 6
eda_r_values    = [0.81, 0.67, 0.41, 0.39]           # from Report 2

fi_df = pd.DataFrame({
    'Feature':     feature_labels,
    'Importance':  rf_tuned.feature_importances_,
    'LR_Coef':     lr_coefficients,
    'EDA_r':       eda_r_values,
}).sort_values('Importance', ascending=True)

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.barh(fi_df['Feature'], fi_df['Importance'],
               color='#2e8b57', edgecolor='white', height=0.5)

for bar, (_, row) in zip(bars, fi_df.iterrows()):
    val = row['Importance']
    ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2,
            f'{val:.4f}', va='center', ha='left',
            fontsize=10.5, fontweight='bold')
    ax.text(
        fi_df['Importance'].max() + 0.12,
        bar.get_y() + bar.get_height() / 2,
        f"LR coef={row['LR_Coef']:.2f}  |  EDA r={row['EDA_r']:+.2f}",
        va='center', ha='left', fontsize=8.5, color='gray'
    )

ax.set_xlabel('Feature Importance (Gini importance)', fontsize=11)
ax.set_title(
    'Feature Importance — Random Forest vs. LR Coefficients & EDA correlation',
    fontsize=12, fontweight='bold', pad=12
)
ax.set_xlim(0, fi_df['Importance'].max() + 0.6)
plt.tight_layout()

path11 = os.path.join(OUTPUT_DIR, 'plot11_rf_feature_importance.png')
plt.savefig(path11, dpi=150, bbox_inches='tight')
plt.show()
print(f"  Saved: {path11}")

top_feat = fi_df.sort_values('Importance', ascending=False).iloc[0]
print(f"\n  Top RF feature: {top_feat['Feature']} "
      f"(importance={top_feat['Importance']:.4f})")

# ============================================================
# PLOT 12: LR vs RF Comparison — CV RMSE fold distribution
# US-VD-08
# ============================================================
fig, ax = plt.subplots(figsize=(8, 6))

box_data = [LR_CV_RMSE_FOLDS, cv_rmse_tuned]
bp = ax.boxplot(box_data, tick_labels=['Linear Regression', 'Random Forest (Tuned)'],
                 patch_artist=True, widths=0.5,
                 medianprops=dict(color='red', linewidth=2))
for patch, color in zip(bp['boxes'], ['steelblue', '#2e8b57']):
    patch.set_facecolor(color)
    patch.set_alpha(0.6)

# overlay individual fold points
for i, folds in enumerate(box_data, start=1):
    x_jitter = np.random.normal(i, 0.04, size=len(folds))
    ax.scatter(x_jitter, folds, color='black', s=30, zorder=5, alpha=0.7)

# mean markers
ax.scatter([1, 2], [LR_CV_RMSE_FOLDS.mean(), cv_rmse_tuned.mean()],
           marker='D', color='gold', s=90, zorder=6,
           edgecolors='black', linewidth=1, label='Mean RMSE')

ax.set_ylabel('CV RMSE per fold (Wh)', fontsize=11)
ax.set_title('CV RMSE Distribution — Linear Regression vs. Random Forest (5-Fold)',
             fontsize=12, fontweight='bold', pad=12)
ax.legend(fontsize=9, loc='upper left')

plt.tight_layout()
path12 = os.path.join(OUTPUT_DIR, 'plot12_model_comparison.png')
plt.savefig(path12, dpi=150, bbox_inches='tight')
plt.show()
print(f"  Saved: {path12}")

# ============================================================
# SUMMARY — Numbers to copy into Template 4
# ============================================================
print("\n" + "=" * 60)
print("SUMMARY — NUMBERS FOR TEMPLATE 4")
print("=" * 60)

print("""
--- SECTION 4: Model Comparison Table ---
Model               | Train RMSE | Test RMSE | Test MAE | Test R2 | CV RMSE (mean+/-std)
LR (Report 3)       | {:.4f}     | {:.4f}    | {:.4f}   | {:.4f}  | {:.4f} +/- {:.4f}
RF Default          | {:.4f}     | {:.4f}    | {:.4f}   | {:.4f}  | {:.4f} +/- {:.4f}
RF Tuned            | {:.4f}     | {:.4f}    | {:.4f}   | {:.4f}  | {:.4f} +/- {:.4f}
""".format(
    2.3874, LR_TEST_RMSE, LR_TEST_MAE, LR_TEST_R2, LR_CV_RMSE_FOLDS.mean(), LR_CV_RMSE_FOLDS.std(),
    train_rmse_def, test_rmse_def, test_mae_def, test_r2_def, cv_rmse_default.mean(), cv_rmse_default.std(),
    train_rmse_tuned, test_rmse_tuned, test_mae_tuned, test_r2_tuned, cv_rmse_tuned.mean(), cv_rmse_tuned.std(),
))

print(f"--- SECTION 5: Statistical Validation ---")
print(f"Paired t-test  : t={t_stat:.4f}, p={t_pvalue:.4f}")
print(f"Wilcoxon test  : stat={w_stat:.4f}, p={w_pvalue:.4f}")
print(f"95% CI LR RMSE : [{lr_ci[0]:.4f}, {lr_ci[1]:.4f}]")
print(f"95% CI RF RMSE : [{rf_ci[0]:.4f}, {rf_ci[1]:.4f}]")

print(f"\n--- SECTION 6: Error Analysis — worst 5 flights ---")
print(worst5[cols_to_show].round(3).to_string(index=False))

print(f"\n--- Best hyperparameters (for Section 3 config table) ---")
print(grid_search.best_params_)

print("\n" + "=" * 60)
print("DONE — 4 plots saved to output/")
print("plot9_rf_actual_vs_predicted.png")
print("plot10_rf_residual_plot.png")
print("plot11_rf_feature_importance.png")
print("plot12_model_comparison.png")
print("=" * 60)