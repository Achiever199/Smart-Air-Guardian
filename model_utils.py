import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split

# -------------------------------
# Data Generator
# -------------------------------
def generate_mock_data(days=1000):
    np.random.seed(42)
    dates = pd.date_range(start='2021-01-01', periods=days, freq='D')

    temp = 25 + 10 * np.sin(np.arange(days) * 2 * np.pi / 365) + np.random.normal(0, 2, days)
    humidity = 50 + 20 * np.cos(np.arange(days) * 2 * np.pi / 365) + np.random.normal(0, 5, days)
    wind_speed = np.random.uniform(2, 15, days)

    aqi = 100 + (30 - temp) + (humidity * 0.5) - (wind_speed * 2) + np.random.normal(0, 10, days)
    aqi = np.clip(aqi, 20, 450)

    return pd.DataFrame({
        "date": dates,
        "temp": temp,
        "humidity": humidity,
        "wind_speed": wind_speed,
        "pm25": aqi * 0.6
    })

# -------------------------------
# Feature Engineering
# -------------------------------
def prepare_features(df):
    df = df.copy()
    df["target_pm25"] = df["pm25"].shift(-1)

    for i in range(1, 4):
        df[f"pm25_lag_{i}"] = df["pm25"].shift(i)

    df["rolling_mean_7"] = df["pm25"].rolling(7).mean()
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.dayofweek

    return df.dropna()

# -------------------------------
# AQI Classification
# -------------------------------
def classify_aqi(val):
    if val < 50:
        return "Safe"
    elif val < 150:
        return "Moderate"
    else:
        return "Hazardous"

# -------------------------------
# Train Models
# -------------------------------
def train_models():
    df = generate_mock_data()
    data = prepare_features(df)

    X = data.drop(["date", "target_pm25"], axis=1)
    y_reg = data["target_pm25"]
    y_clf = data["pm25"].apply(classify_aqi)

    X_train, X_test, y_reg_train, _, y_clf_train, _ = train_test_split(
        X, y_reg, y_clf, test_size=0.2, shuffle=False
    )

    reg = XGBRegressor(n_estimators=120, learning_rate=0.05)
    clf = LGBMClassifier(n_estimators=120, learning_rate=0.05)

    reg.fit(X_train, y_reg_train)
    clf.fit(X_train, y_clf_train)

    return df, X_test.iloc[[-1]], reg, clf
