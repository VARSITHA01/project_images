import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor, XGBClassifier

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    f1_score,
    roc_curve,
    auc
)

from prophet import Prophet

# Load Dataset
df = pd.read_csv(r"D:\BI\data\updatedBII1.csv")

df.rename(columns={'month -year': 'month_year'}, inplace=True)

# Correct datetime format
df['month_year'] = pd.to_datetime(
    df['month_year'],
    format='%d-%b-%y',
    errors='coerce'
)

# Vodafone Idea only
df = df[df['company'] == 'VI'].copy()

# Feature Engineering
df['DSubscribers'] = df['total_subscribers'].diff()

for lag in (1, 2, 3):
    df[f'subs_lag_{lag}'] = df['total_subscribers'].shift(lag)
    df[f'arpu_lag_{lag}'] = df['ARPU_rupee'].shift(lag)

df['month'] = df['month_year'].dt.month

df = df.dropna()

# Features
X = df[
    [
        'subs_lag_1',
        'subs_lag_2',
        'subs_lag_3',
        'arpu_lag_1',
        'arpu_lag_2',
        'arpu_lag_3',
        'InfraIndex',
        'active_ratio',
        'Revenue_per_Subscriber',
        'month'
    ]
]

y = df['DSubscribers']

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    shuffle=False
)

# 
# Regression Models
# 
models = {
    'Linear Regression': LinearRegression(),

    'Random Forest': RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ),

    'XGBoost': XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        objective='reg:squarederror',
        random_state=42
    )
}

results = []

for name, model in models.items():

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, pred)

    rmse = np.sqrt(mean_squared_error(y_test, pred))

    r2 = r2_score(y_test, pred)

    results.append([name, mae, rmse, r2])

# 
# Prophet Forecast Comparison
prophet_df = df[['month_year', 'ARPU_rupee']].rename(
    columns={'month_year': 'ds', 'ARPU_rupee': 'y'}
)

m = Prophet()

m.fit(prophet_df)

future = m.make_future_dataframe(periods=3, freq='ME')

forecast = m.predict(future)

actual = prophet_df['y'].tail(3).values

predicted = forecast['yhat'].tail(3).values

mae = mean_absolute_error(actual, predicted)

rmse = np.sqrt(mean_squared_error(actual, predicted))

r2 = r2_score(actual, predicted)

results.append(['Prophet (ARPU)', mae, rmse, r2])

# Save Regression Results
result_df = pd.DataFrame(
    results,
    columns=['Model', 'MAE', 'RMSE', 'R2']
)

print(result_df)

result_df.to_csv(
    r"D:\BI\visuals\model_comparison.csv",
    index=False
)

# Graphical Comparison
plt.figure(figsize=(10, 6))

plt.bar(result_df['Model'], result_df['R2'])

plt.title('Model Comparison by R² Score')

plt.ylabel('R² Score')

plt.xticks(rotation=30)

plt.tight_layout()

plt.savefig(r"D:\BI\visuals\model_comparison_graph.png")

plt.close()

# Classification for ROC
df['Direction'] = np.where(df['DSubscribers'] > 0, 1, 0)

y_class = df['Direction']

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X,
    y_class,
    test_size=0.2,
    shuffle=False
)

clf = XGBClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=4,
    objective='binary:logistic',
    eval_metric='logloss',
    use_label_encoder=False,
    base_score=0.5,
    random_state=42
)

clf.fit(X_train_c, y_train_c)

pred_class = clf.predict(X_test_c)

pred_prob = clf.predict_proba(X_test_c)[:, 1]

# Accuracy + F1 Score
# 
acc = accuracy_score(y_test_c, pred_class)

f1 = f1_score(y_test_c, pred_class)

print("Accuracy:", acc)

print("F1 Score:", f1)

# ROC Curve
fpr, tpr, _ = roc_curve(y_test_c, pred_prob)

roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))

plt.plot(fpr, tpr, label=f'AUC = {roc_auc:.2f}')

plt.plot([0, 1], [0, 1], linestyle='--')

plt.xlabel('False Positive Rate')

plt.ylabel('True Positive Rate')

plt.title('ROC Curve - Subscriber Direction Classification')

plt.legend()

plt.tight_layout()

plt.savefig(r"D:\BI\visuals\roc_curve.png")

plt.close()

print("Performance analysis completed successfully")

