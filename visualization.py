import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os

df = pd.read_csv(r"D:\BI\data\updatedBII1.csv")

df.rename(columns={'month -year': 'month_year'}, inplace=True)

df['month_year'] = pd.to_datetime(df['month_year'], errors='coerce')

os.makedirs(r"D:\BI\visuals", exist_ok=True)

# Subscribers by company
plt.figure(figsize=(10,6))
sns.lineplot(data=df, x='month_year', y='total_subscribers', hue='company', marker='o')
plt.title("Monthly Subscribers by Company (2022–2025)")
plt.ylabel("Subscribers (Million)")
plt.xlabel("Month-Year")
plt.xticks(rotation=25)
plt.tight_layout()
plt.savefig(r"D:\BI\visuals\subscribers_by_company.png", dpi=300)
plt.close()

# ARPU trend
plt.figure(figsize=(10,6))
sns.lineplot(data=df, x='month_year', y='ARPU_rupee', hue='company', marker='o')
plt.title("ARPU Trend by Company")
plt.ylabel("ARPU (₹)")
plt.xticks(rotation=25)
plt.tight_layout()
plt.savefig(r"D:\BI\visuals\arpu_by_company.png", dpi=300)
plt.close()

# Heatmap
pivot = df.pivot_table(index='company', columns='month_year', values='active_subscriber_base')

plt.figure(figsize=(14,4))
sns.heatmap(pivot, cmap='YlGnBu', annot=False)
plt.title("Active Subscriber Base % (Heatmap)")
plt.tight_layout()
plt.savefig(r"D:\BI\visuals\vlr_heatmap.png", dpi=300)
plt.close()

# ARPU vs Active
plt.figure(figsize=(8,6))
sns.scatterplot(data=df, x='active_subscriber_base', y='ARPU_rupee', hue='company')
plt.title("ARPU vs Active Subscriber Base %")
plt.tight_layout()
plt.savefig(r"D:\BI\visuals\arpu_vs_active.png", dpi=300)
plt.close()

# VI policy events
event_dates = [pd.to_datetime('2023-03-01'), pd.to_datetime('2024-06-01')]

plt.figure(figsize=(10,6))
sns.lineplot(data=df[df['company'] == 'VI'], x='month_year', y='total_subscribers', marker='o', label='VI')

for d in event_dates:
    plt.axvline(x=d, color='red', linestyle='--')

plt.title("VI Subscribers with Events")
plt.tight_layout()
plt.savefig(r"D:\BI\visuals\vi_subs_events.png", dpi=300)
plt.close()

print("Visualization completed successfully")
