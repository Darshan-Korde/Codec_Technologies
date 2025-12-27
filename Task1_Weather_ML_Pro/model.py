"""
Optimized Weather ML Training Script (LightGBM)
-----------------------------------------------

Trains and saves:
  - Regression model (LightGBM)
  - Classification model (LightGBM)

Produces:
  best_regressor_lgbm.joblib
  best_classifier_lgbm.joblib

Run:
    python model_lgbm.py
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
import lightgbm as lgb
import joblib
import gc

# ======== CONFIG ========
DATA_FILE = "weather_pro.csv"       # Update with your dataset path
SAMPLE_FRAC = 0.2                   # use a fraction to save memory
RANDOM_STATE = 42

# ======== LOAD & SAMPLE ========
print("📥 Loading data...")
df = pd.read_csv(DATA_FILE)

# Ensure necessary columns exist
required_cols = ['Location', 'datetime', 'Humidity_pct', 'Precipitation_mm',
                 'Wind_Speed_kmh', 'Pressure_hPa',  'Temperature_C']
for col in required_cols:
    if col not in df.columns:
        raise ValueError(f"Column '{col}' missing from dataset!")

if SAMPLE_FRAC < 1.0:
    df = df.sample(frac=SAMPLE_FRAC, random_state=RANDOM_STATE).reset_index(drop=True)

print(f"✅ Using {len(df):,} samples for training.")

# ======== FEATURE ENGINEERING ========
print("🧮 Engineering features...")
df['Location_code'] = df['Location'].astype('category').cat.codes
dt = pd.to_datetime(df['datetime'], errors='coerce')
df['hour_sin'] = np.sin(2 * np.pi * dt.dt.hour / 24)
df['hour_cos'] = np.cos(2 * np.pi * dt.dt.hour / 24)
df['day_sin'] = np.sin(2 * np.pi * dt.dt.dayofyear / 365)
df['day_cos'] = np.cos(2 * np.pi * dt.dt.dayofyear / 365)

features = [
    'Location_code', 'hour_sin', 'hour_cos', 'day_sin', 'day_cos',
    'Humidity_pct', 'Precipitation_mm', 'Wind_Speed_kmh', 'Pressure_hPa'
]

df = df.dropna(subset=features + ['Temperature_C'])
X = df[features]
y_reg = df['Temperature_C']
y_clf = (df['Precipitation_mm'] > 0).astype(int)  # binary rain/no-rain

# ======== SPLIT ========
print("✂️ Splitting data...")
X_train, X_test, y_train_reg, y_test_reg = train_test_split(
    X, y_reg, test_size=0.2, random_state=RANDOM_STATE
)
X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
    X, y_clf, test_size=0.2, random_state=RANDOM_STATE
)

# ======== LIGHTGBM PARAMETERS ========
lgbm_params_reg = {
    "objective": "regression",
    "metric": "mae",
    "num_leaves": 31,
    "learning_rate": 0.05,
    "n_estimators": 200,
    "random_state": RANDOM_STATE,
    "n_jobs": -1
}

lgbm_params_clf = {
    "objective": "binary",
    "metric": "binary_logloss",
    "num_leaves": 31,
    "learning_rate": 0.05,
    "n_estimators": 200,
    "random_state": RANDOM_STATE,
    "n_jobs": -1
}

# ======== TRAIN MODELS ========
print("🏋️ Training LightGBM regression model...")
reg_model = lgb.LGBMRegressor(**lgbm_params_reg)
reg_model.fit(X_train, y_train_reg)

print("🏋️ Training LightGBM classification model...")
clf_model = lgb.LGBMClassifier(**lgbm_params_clf)
clf_model.fit(X_train_clf, y_train_clf)

# ======== EVALUATE ========
print("\n📊 Evaluating models...")
y_pred_reg = reg_model.predict(X_test)
y_pred_clf = clf_model.predict(X_test_clf)

print(f"Regression MAE: {mean_absolute_error(y_test_reg, y_pred_reg):.3f}")
print(f"Classification Accuracy: {accuracy_score(y_test_clf, y_pred_clf):.3f}")
print(f"Precision: {precision_score(y_test_clf, y_pred_clf):.3f}")
print(f"Recall: {recall_score(y_test_clf, y_pred_clf):.3f}")
print(f"F1 Score: {f1_score(y_test_clf, y_pred_clf):.3f}")
print("Confusion Matrix:\n", confusion_matrix(y_test_clf, y_pred_clf))

# ======== SAVE ========
joblib.dump(reg_model, "regressor_lgbm_2.joblib")
joblib.dump(clf_model, "classifier_lgbm_2.joblib")
print("\n✅ LightGBM models saved successfully!")

# Free memory
del df, X, y_reg, y_clf
gc.collect()
