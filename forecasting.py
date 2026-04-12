import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from prophet import Prophet
from xgboost import XGBRegressor
from explainable_ai import run_shap

# CONFIG
CSV_PATH = r"D:\BI\data\updatedBII1.csv"
OUTDIR = r"D:\BI\vi_forecast_outputs"
VISUALDIR = r"D:\BI\visuals"

os.makedirs(OUTDIR, exist_ok=True)
os.makedirs(VISUALDIR, exist_ok=True)

N_SIM = 2000
PRED_MONTHS = 12

# 1. Load Dataset
df = pd.read_csv(CSV_PATH)

df.rename(columns={'month -year': 'month_year'}, inplace=True)

df['AGR_dummy'] = np.where(df['month_year'] >= '2022-09-01', 1, 0)
df['Policy_dummy_Feb2023'] = np.where(df['month_year'] >= '2023-02-01', 1, 0)

df['month_year'] = pd.to_datetime(df['month_year'], errors='coerce')

df = df.sort_values('month_year').reset_index(drop=True)

# Required Columns Check

required = [
    'company',
    'month_year',
    'total_subscribers',
    'ARPU_rupee',
    'InfraIndex',
    'active_ratio',
    'AGR_dummy',
    'market_share_%',
    'Revenue_per_Subscriber',
    'active_subscriber_base'
]

missing = [c for c in required if c not in df.columns]

if missing:
    raise ValueError("Missing columns in CSV: " + ", ".join(missing))


# Filter Vodafone Idea only
vi = df[df['company'] == 'VI'].copy().reset_index(drop=True)

vi = vi.sort_values('month_year').reset_index(drop=True)

# Subscriber Change Target
vi['DSubscribers'] = vi['total_subscribers'].diff().fillna(0)

# Lag Features
for lag in (1, 2, 3):
    vi[f'subs_lag_{lag}'] = vi['total_subscribers'].shift(lag)
    vi[f'arpu_lag_{lag}'] = vi['ARPU_rupee'].shift(lag)

vi['month'] = vi['month_year'].dt.month
vi['year'] = vi['month_year'].dt.year

vi = vi.dropna().reset_index(drop=True)

# 2. ARPU Forecast using Prophet
prophet_df = vi[
    ['month_year', 'ARPU_rupee', 'InfraIndex', 'active_ratio', 'AGR_dummy']
].rename(columns={'month_year': 'ds', 'ARPU_rupee': 'y'})

m_arpu = Prophet(interval_width=0.90)

m_arpu.add_regressor('InfraIndex')
m_arpu.add_regressor('active_ratio')
m_arpu.add_regressor('AGR_dummy')

m_arpu.fit(prophet_df)

future_arpu = m_arpu.make_future_dataframe(periods=PRED_MONTHS, freq='M')

last_vals = vi.iloc[-1]

for col in ['InfraIndex', 'active_ratio', 'AGR_dummy']:
    future_arpu[col] = last_vals[col]

arpu_forecast = m_arpu.predict(future_arpu)

arpu_pred = arpu_forecast[
    ['ds', 'yhat', 'yhat_lower', 'yhat_upper']
].tail(PRED_MONTHS).reset_index(drop=True)

# 3. XGBoost Subscriber Prediction
feature_cols = [
    'subs_lag_1',
    'subs_lag_2',
    'subs_lag_3',
    'arpu_lag_1',
    'arpu_lag_2',
    'arpu_lag_3',
    'InfraIndex',
    'active_ratio',
    'AGR_dummy',
    'month',
    'Revenue_per_Subscriber'
]

X = vi[feature_cols]
y = vi['DSubscribers']

rf = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1,
    objective='reg:squarederror'
)

rf.fit(X, y)

# Explainable AI (SHAP)
run_shap(rf, X)

# Feature Importance
fi = pd.Series(
    rf.feature_importances_,
    index=feature_cols
).sort_values(ascending=False)

# 4. Future Subscriber Forecast
last_row = vi.iloc[-1].copy()

pred_steps = []

current_row = last_row.copy()

for i in range(PRED_MONTHS):

    fv = {}

    fv['subs_lag_1'] = current_row['total_subscribers']
    fv['subs_lag_2'] = vi['total_subscribers'].iloc[-2]
    fv['subs_lag_3'] = vi['total_subscribers'].iloc[-3]

    arpu_pred_i = arpu_pred.loc[i, 'yhat']

    fv['arpu_lag_1'] = current_row['ARPU_rupee']
    fv['arpu_lag_2'] = vi['ARPU_rupee'].iloc[-2]
    fv['arpu_lag_3'] = vi['ARPU_rupee'].iloc[-3]

    fv['InfraIndex'] = last_vals['InfraIndex']
    fv['active_ratio'] = last_vals['active_ratio']
    fv['AGR_dummy'] = last_vals['AGR_dummy']

    fv['month'] = (
        current_row['month_year'] + pd.DateOffset(months=1)
    ).month

    fv['Revenue_per_Subscriber'] = last_vals['Revenue_per_Subscriber']

    Xpred = pd.DataFrame([fv])[feature_cols]

    pred_delta = rf.predict(Xpred)[0]

    trend = vi['DSubscribers'].tail(6).mean()

    ensemble_delta = 0.7 * pred_delta + 0.3 * trend

    new_total = max(0, current_row['total_subscribers'] + ensemble_delta)

    new_row = current_row.copy()

    new_row['month_year'] = current_row['month_year'] + pd.DateOffset(months=1)
    new_row['total_subscribers'] = new_total
    new_row['ARPU_rupee'] = arpu_pred_i

    pred_steps.append({
        'month_year': new_row['month_year'],
        'pred_total_subs': new_total
    })

    current_row = new_row

pred_df = pd.DataFrame(pred_steps)

# 5. Survival Simulation
def run_simulation(n_sims=1000):

    sims = np.zeros((n_sims, PRED_MONTHS))

    for s in range(n_sims):

        cur_total = vi['total_subscribers'].iloc[-1]
        cur_arpu = vi['ARPU_rupee'].iloc[-1]

        for t in range(PRED_MONTHS):

            arpu_sim = arpu_pred.loc[t, 'yhat']

            epsilon = np.random.normal(0, 0.015)

            growth_rate = 0.35 * (arpu_sim / cur_arpu - 1) + epsilon

            new_total = max(0, cur_total * (1 + growth_rate))

            sims[s, t] = new_total

            cur_total = new_total
            cur_arpu = arpu_sim

    return sims

sims_base = run_simulation(N_SIM)

# 6. Market Share Forecast
ms_df = vi[['month_year', 'market_share_%']].rename(
    columns={'month_year': 'ds', 'market_share_%': 'y'}
)

m_ms = Prophet(interval_width=0.90)

m_ms.fit(ms_df)

future_ms = m_ms.make_future_dataframe(periods=PRED_MONTHS, freq='M')

ms_forecast = m_ms.predict(future_ms)

ms_pred = ms_forecast[['ds', 'yhat']].tail(PRED_MONTHS)


plt.figure(figsize=(10,6))
plt.plot(vi['month_year'], vi['total_subscribers'], label='Historical')
plt.plot(pred_df['month_year'], pred_df['pred_total_subs'], label='Predicted')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, 'vi_subs_prediction.png'))
plt.close()

plt.figure(figsize=(10,6))
plt.plot(vi['month_year'], vi['ARPU_rupee'], label='Historical')
plt.plot(arpu_pred['ds'], arpu_pred['yhat'], label='Forecast')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, 'vi_arpu_forecast.png'))
plt.close()

plt.figure(figsize=(10,6))
plt.plot(np.percentile(sims_base, 50, axis=0))
plt.tight_layout()
plt.savefig(os.path.join(OUTDIR, 'vi_survival_simulation.png'))
plt.close()

fi.to_csv(os.path.join(OUTDIR, 'vi_feature_importance.csv'))

print("Forecasting completed successfully")
