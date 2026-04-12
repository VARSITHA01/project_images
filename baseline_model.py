import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score


df = pd.read_csv(r"D:\BI\data\updatedBII1.csv")

df = df.drop(columns=['month -year','company'], errors='ignore')

X = df[['total_subscribers',
        'revenue',
        'total_expenses_in_cr',
        'active_subscriber_base',
        'VLR_subscribers_cr',
        'market_share_wireless']]

y = df['ARPU_rupee']

# 3 Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4 Train Model
model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# 6 Evaluation Metrics
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Model Performance (Test Set)")
print("MAE:", mae)
print("R² Score:", r2)

# 7 Cross Validation

cv_scores = cross_val_score(model, X, y, cv=5, scoring='r2')

print("\nCross Validation Results")
print("R² scores:", cv_scores)
print("Average R²:", cv_scores.mean())