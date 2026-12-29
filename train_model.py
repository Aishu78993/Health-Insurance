import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# 1. Load and check the data
df = pd.read_csv("insurance.csv")
print("Rows, columns:", df.shape)
print("Missing values:\n", df.isnull().sum())
df = df.drop_duplicates()

# 2. One-hot encode the text columns
X = pd.get_dummies(df.drop(columns="charges"), columns=["sex", "smoker", "region"], dtype=int)
y = df["charges"]

# 3. 80% for training, 20% for testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Train
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# 5. Evaluate on data the model has not seen
pred = model.predict(X_test)
print("R2 :", round(r2_score(y_test, pred), 3))
print("MAE:", round(mean_absolute_error(y_test, pred), 2))

# 6. Which features matter most
print(pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False))

# 7. Save for the web app
joblib.dump((model, list(X.columns)), "model.pkl")
