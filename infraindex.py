from sklearn.preprocessing import MinMaxScaler
import pandas as pd

# Load updated dataset
df = pd.read_csv(r"D:\BI\data\updatedBII1.csv")

scaler = MinMaxScaler()

# Select features for InfraIndex
infra_df = df[
    ['VLR_subscribers_cr',
     'active_ratio',
     'Revenue_per_Subscriber',
     'Expense Ratio']
].copy()

# Normalize each feature
infra_df['VLR_norm'] = scaler.fit_transform(infra_df[['VLR_subscribers_cr']])

infra_df['active_norm'] = scaler.fit_transform(infra_df[['active_ratio']])

infra_df['rev_norm'] = scaler.fit_transform(infra_df[['Revenue_per_Subscriber']])

infra_df['expense_norm'] = scaler.fit_transform(infra_df[['Expense Ratio']])

# Weighted InfraIndex
df['InfraIndex'] = (
    0.35 * infra_df['VLR_norm']
    + 0.35 * infra_df['active_norm']
    + 0.20 * infra_df['rev_norm']
    - 0.10 * infra_df['expense_norm']
)

# Round
df['InfraIndex'] = df['InfraIndex'].round(3)

# Save back
df.to_csv(r"D:\BI\data\updatedBII1.csv", index=False)

print("InfraIndex completed successfully")