import pandas as pd

# Load dataset
df = pd.read_csv(r"D:\BI\data\updatedBII1.csv")

# Feature Engineering
#

df['Profit Margin (%)'] = (
    df['PROFIT /(LOSS) AFTER TAX in_cr'] / df['revenue']
) * 100

df['Expense Ratio'] = (
    df['total_expenses_in_cr'] / df['revenue']
)

df['Revenue_per_Subscriber'] = (
    df['revenue'] / df['total_subscribers']
)

df['subs_lag1'] = (
    df.groupby('company')['total_subscribers'].shift(1)
)

df['subs_growth_pct'] = (
    (df['total_subscribers'] - df['subs_lag1']) / df['subs_lag1']
)

df['arpu_lag1'] = (
    df.groupby('company')['ARPU_rupee'].shift(1)
)

df['active_ratio'] = (
    df['active_subscriber_base'] / 100.0
)

df['vrl_drop_pct'] = (
    df.groupby('company')['VLR_subscribers_cr'].pct_change()
)

# Round selected columns

cols = [
    'subs_lag1',
    'subs_growth_pct',
    'arpu_lag1',
    'active_ratio',
    'vrl_drop_pct'
]

df[cols] = df[cols].round(3)

# Save updated dataset

df.to_csv(r"D:\BI\data\updatedBII1.csv", index=False)

print(" Feature engineering completed successfully")