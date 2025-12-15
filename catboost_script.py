import pandas as pd
import numpy as np
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, precision_recall_curve, auc

df = pd.read_csv("final_dataset.csv")

X = df.drop(columns=["target"])
X['is_weekend'] = X['dayofweek'].isin([5,6]).astype(int)

def part_of_day(hour):
    if hour < 6: return 'night'
    elif hour < 12: return 'morning'
    elif hour < 18: return 'afternoon'
    else: return 'evening'
X['part_of_day'] = X['hour'].apply(part_of_day)

# 2a. Fraction of logins last 7 days over last 30 days
X['logins_7d_over_30d_ratio'] = X['logins_last_7_days'] / (X['logins_last_30_days'] + 1e-6)

# 2b. Rolling mean / std deviation ratios
X['login_freq_7d_vs_30d_ratio'] = X['login_frequency_7d'] / (X['login_frequency_30d'] + 1e-6)

# 2c. Change in OS / device frequency
X['os_change_ratio'] = X['monthly_os_changes'] / (X['monthly_os_changes'].max() + 1e-6)
X['device_change_ratio'] = X['monthly_phone_model_changes'] / (X['monthly_phone_model_changes'].max() + 1e-6)

# If someone logs in more than 3 std deviations away from avg
X['high_login_zscore'] = (X['avg_login_interval_30d'] - X['avg_login_interval_30d'].mean()) / (X['std_login_interval_30d'] + 1e-6)
X['high_login_zscore_flag'] = (X['high_login_zscore'].abs() > 2).astype(int)

# 4a. OS + Device change
X['os_device_change'] = X['monthly_os_changes'] * X['monthly_phone_model_changes']

# 4b. Login behavior by part of day
X['logins_per_hour'] = X['logins_last_7_days'] / (X['hour'] + 1e-6)

# 3a. High burstiness + high frequency → suspicious
X['bursty_and_frequent'] = X['burstiness_login_interval'] * X['logins_last_7_days']

# 3b. Variability ratio
X['interval_std_over_mean'] = X['std_login_interval_30d'] / (X['avg_login_interval_30d'] + 1e-6)

# 3c. Exponentially weighted features
X['ewm_vs_avg'] = X['ewm_login_interval_7d'] / (X['avg_login_interval_30d'] + 1e-6)

# Abrupt changes in behavior (most important for fraud detection)
X['login_acceleration'] = X['login_frequency_7d'] - X['login_frequency_30d']
X['sudden_activity_spike'] = ((X['logins_last_7_days'] / 7) > (X['logins_last_30_days'] / 30) * 2).astype(int)

# Recent device/OS change flags
X['recent_os_change_flag'] = (X['monthly_os_changes'] > 0).astype(int)
X['recent_device_change_flag'] = (X['monthly_phone_model_changes'] > 0).astype(int)
X['any_recent_change'] = (X['recent_os_change_flag'] | X['recent_device_change_flag']).astype(int)
X['multiple_changes'] = ((X['monthly_os_changes'] > 1) | (X['monthly_phone_model_changes'] > 1)).astype(int)

# Composite risk score (combines multiple signals)
X['risk_score'] = (
    X['high_login_zscore_flag'] * 2 +
    X['any_recent_change'] * 3 +
    X['sudden_activity_spike'] * 2 +
    (X['logins_7d_over_30d_ratio'] > 0.8).astype(int) +
    X['multiple_changes'] * 4
)

# Changes + high activity (very suspicious)
X['change_with_high_activity'] = ((X['any_recent_change'] == 1) & 
                                   (X['logins_last_7_days'] > X['logins_last_7_days'].quantile(0.75))).astype(int)

# Suspicious hours (night logins)
X['risky_hour'] = X['hour'].isin([0, 1, 2, 3, 4, 5, 22, 23]).astype(int)
X['night_with_change'] = ((X['part_of_day'] == 'night') & (X['any_recent_change'] == 1)).astype(int)

# Extreme velocity of activity change
X['extreme_velocity'] = (X['login_acceleration'].abs() > X['login_acceleration'].quantile(0.95)).astype(int)

# Multidimensional variability score
X['login_variability_score'] = X['burstiness_login_interval'] * X['interval_std_over_mean'] * (1 + X['os_device_change'])

# Consistency of behavior (low value = suspicious)
X['consistency_score'] = 1 / (1 + X['burstiness_login_interval'] + X['os_device_change'])

# Frequency + variability
X['freq_variability_product'] = X['logins_last_7_days'] * X['interval_std_over_mean']

# Deviation from typical behavior
X['deviation_score'] = abs(X['logins_last_7_days'] - X['logins_last_30_days'] / 4.3) / (X['logins_last_30_days'] / 4.3 + 1e-6)

# Extreme login frequency values
X['extreme_login_freq'] = ((X['logins_last_7_days'] > X['logins_last_7_days'].quantile(0.95)) | 
                           (X['logins_last_7_days'] < X['logins_last_7_days'].quantile(0.05))).astype(int)

y = df["target"]

categoricals = ["last_os_categorical", "last_phone_model_categorical", "direction", "part_of_day"]
    
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = CatBoostClassifier(
    iterations=1000,
    learning_rate=0.015,
    depth=7,
    loss_function="Logloss",
    class_weights=[1, 25],
    l2_leaf_reg=3,
    bootstrap_type='Bernoulli',
    subsample=0.85,
    random_seed=42,
    verbose=False
)

model.fit(X_train, y_train, cat_features=categoricals)

probs = model.predict_proba(X_test)[:, 1]

y_pred = (probs > 0.3).astype(int)

print("\n=== REPORT ===")
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))

roc_auc = roc_auc_score(y_test, probs)
print("ROC-AUC:", roc_auc)

precision, recall, thresholds = precision_recall_curve(y_test, probs)
pr_auc = auc(recall, precision)
print("PR-AUC:", pr_auc)