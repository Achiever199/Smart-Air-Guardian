import pandas as pd
import numpy as np

from xgboost import XGBRegressor
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split


# cities included in the simulation
CITIES = ["Delhi", "Agra", "Kolkata", "Mumbai", "Chennai"]


# generate synthetic air quality dataset
def generate_mock_data(days=365):

    np.random.seed(42)

    all_data = []

    for city in CITIES:

        dates = pd.date_range(start="2023-01-01", periods=days)

        temp = 25 + 8*np.sin(np.arange(days)*2*np.pi/365) + np.random.normal(0,2,days)

        humidity = 50 + 15*np.cos(np.arange(days)*2*np.pi/365) + np.random.normal(0,5,days)

        wind_speed = np.random.uniform(2,12,days)

        # pollution formula
        aqi = 100 + (30-temp) + (humidity*0.4) - (wind_speed*2) + np.random.normal(0,10,days)

        aqi = np.clip(aqi, 20, 400)

        city_df = pd.DataFrame({
            "city": city,
            "date": dates,
            "temp": temp,
            "humidity": humidity,
            "wind_speed": wind_speed,
            "pm25": aqi * 0.6
        })

        all_data.append(city_df)

    df = pd.concat(all_data)

    return df



# AQI classification
def classify_aqi(val):

    if val < 50:
        return "Safe"

    elif val < 150:
        return "Moderate"

    else:
        return "Hazardous"



# feature engineering
def prepare_features(df):

    df = df.copy()

    df["target_pm25"] = df.groupby("city")["pm25"].shift(-1)

    df["pm25_lag1"] = df.groupby("city")["pm25"].shift(1)

    df["rolling_mean_7"] = df.groupby("city")["pm25"].rolling(7).mean().reset_index(level=0, drop=True)

    df["month"] = df["date"].dt.month

    df["day"] = df["date"].dt.dayofweek

    return df.dropna()



# training models
def train_models():

    df = generate_mock_data()

    data = prepare_features(df)

    X = data[["temp","humidity","wind_speed","pm25_lag1","rolling_mean_7","month","day"]]

    y_reg = data["target_pm25"]

    y_clf = data["pm25"].apply(classify_aqi)


    X_train, X_test, y_reg_train, _, y_clf_train, _ = train_test_split(
        X, y_reg, y_clf, test_size=0.2, shuffle=False
    )


    reg_model = XGBRegressor(
        n_estimators=120,
        learning_rate=0.05
    )

    clf_model = LGBMClassifier(
        n_estimators=120,
        learning_rate=0.05
    )


    reg_model.fit(X_train, y_reg_train)

    clf_model.fit(X_train, y_clf_train)


    latest_row = X_test.iloc[[-1]]

    return df, latest_row, reg_model, clf_model
