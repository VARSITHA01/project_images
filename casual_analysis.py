# 
# Step 0: Imports
import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.tsa.stattools import grangercausalitytests
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: Load & Preprocess
df = pd.read_csv(r"D:\BI\data\updatedBII1.csv")
df.rename(columns={'month -year': 'month_year'}, inplace=True)

df['month_year'] = pd.to_datetime(df['month_year'])
df = df.sort_values(['company', 'month_year'])

# Monthly subscriber change
df['DSubscribers'] = df.groupby('company')['total_subscribers'].diff()

# Lagged variables for time series effects
df['subs_lag1'] = df.groupby('company')['total_subscribers'].shift(1)
df['arpu_lag1'] = df.groupby('company')['ARPU_rupee'].shift(1)

# Policy Dummy for AGR / Political events
df['AGR_dummy'] = np.where(df['month_year'] >= '2022-09-01', 1, 0)
df['Policy_dummy_Feb2023'] = np.where(df['month_year'] >= '2023-02-01', 1, 0)

# Treated dummy for DiD (VI as treated)
df['treated'] = np.where(df['company'] == 'VI', 1, 0)
df['interaction'] = df['AGR_dummy'] * df['treated']

# Step 2: Regression Analysis - Political vs Infra Effects
vi_df = df[df['company'] == 'VI'].copy()
vi_df = vi_df.dropna(subset=['DSubscribers', 'InfraIndex', 'ARPU_rupee', 'total_expenses_in_cr', 'active_ratio'])

# Regression with multiple variables
model_vi = smf.ols(
    'DSubscribers ~ AGR_dummy + InfraIndex + ARPU_rupee + total_expenses_in_cr + active_ratio + Revenue_per_Subscriber',
    data=vi_df
).fit()

print("=== Regression Results: Vodafone Idea ===")
print(model_vi.summary())

# 
# Step 3: Difference-in-Differences (DiD) - Compare VI vs Others

df_did = df.dropna(subset=['total_subscribers'])

diff_model = smf.ols('total_subscribers ~ AGR_dummy + treated + interaction', data=df_did).fit()
print("\n=== Difference-in-Differences Results ===")
print(diff_model.summary())

# Step 4: Granger Causality - InfraIndex -> Subscriber Change
granger_df = vi_df[['DSubscribers', 'InfraIndex']].dropna()
print("\n=== Granger Causality Test (InfraIndex -> DSubscribers) ===")
grangercausalitytests(granger_df[['DSubscribers', 'InfraIndex']], maxlag=3, verbose=True)

# Step 5: Visualizations

# Subscriber change over time with AGR events
plt.figure(figsize=(12,5))
plt.plot(vi_df['month_year'], vi_df['DSubscribers'], marker='o', label='Δ Subscribers')
plt.axvline(pd.to_datetime('2022-09-01'), color='red', linestyle='--', label='AGR Event')
plt.axvline(pd.to_datetime('2023-02-01'), color='orange', linestyle='--', label='Feb 2023 Policy')
plt.title('Vodafone Idea: Subscriber Change vs Policy Events')
plt.xlabel('Month-Year')
plt.ylabel('Δ Subscribers')
plt.legend()
plt.show()

# InfraIndex vs Subscriber Change
plt.figure(figsize=(8,5))
sns.scatterplot(x='InfraIndex', y='DSubscribers', data=vi_df)
plt.title('Infrastructure Impact on Subscriber Change')
plt.show()

# ARPU vs Subscriber Change
plt.figure(figsize=(8,5))
sns.scatterplot(x='ARPU_rupee', y='DSubscribers', data=vi_df)
plt.title('ARPU Impact on Subscriber Change')
plt.show()

# Market Share vs Subscriber Change (political vs non-political period)
plt.figure(figsize=(10,5))
for comp in df['company'].unique():
    comp_df = df[df['company'] == comp]
    plt.plot(comp_df['month_year'], comp_df['market_share_%'], label=comp)
plt.axvline(pd.to_datetime('2022-09-01'), color='red', linestyle='--', label='AGR Event')
plt.title('Market Share Dynamics by Company')
plt.xlabel('Month-Year')
plt.ylabel('Market Share (%)')
plt.legend()
plt.show()

# Step 6: Interpretation Guide
#
print("\n\n=== Interpretation Guide ===")
print("1️⃣ AGR_dummy significant → Political/policy effects impact subscribers.")
print("2️⃣ InfraIndex significant → Infrastructure improvements affect subscribers.")
print("3️⃣ ARPU_rupee / Revenue_per_Subscriber → Financial health and pricing effects.")
print("4️⃣ Diff-in-Diff interaction term significant → VI uniquely affected by policy compared to others.")
print("5️⃣ Granger test p-value < 0.05 → InfraIndex Granger-causes subscriber changes (predictive effect).")
print("6️⃣ Market share plots → Visual check of political vs infrastructure effects on competition.")
