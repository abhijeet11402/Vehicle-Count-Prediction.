# Vehicle Count Prediction From Sensor Data

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

def generate_sensor_data(n=5000):
    timestamps = pd.date_range(start="2025-01-01", periods=n, freq="s")

    speed = np.random.normal(loc=50, scale=10, size=n).clip(0, 120)
    distance = np.random.normal(loc=2.5, scale=0.5, size=n).clip(0.5, 5)
    sensor_value = np.random.normal(loc=1.0, scale=0.2, size=n).clip(0.1, 3)
    lane = np.random.randint(1, 4, size=n)

    vehicle_count = (speed * 0.05 + 
                     (3 - distance) * 2 +
                     sensor_value * 4 +
                     np.random.normal(0, 2, n)).clip(0)

    df = pd.DataFrame({
        "timestamp": timestamps,
        "speed": speed,
        "distance": distance,
        "sensor_value": sensor_value,
        "lane": lane,
        "vehicle_count": vehicle_count.astype(int)
    })

    return df

df = generate_sensor_data()
df['timestamp'] = pd.to_datetime(df['timestamp'])
df['hour'] = df['timestamp'].dt.hour
df['minute'] = df['timestamp'].dt.minute

df['speed_rolling'] = df['speed'].rolling(window=5).mean().fillna(method="bfill")
df['distance_rolling'] = df['distance'].rolling(window=5).mean().fillna(method="bfill")
df['sensor_rolling'] = df['sensor_value'].rolling(window=5).mean().fillna(method="bfill")

df['lag_1'] = df['vehicle_count'].shift(1).fillna(method="bfill")
df['lag_2'] = df['vehicle_count'].shift(2).fillna(method="bfill")

features = ['speed', 'distance', 'sensor_value', 'lane',
            'hour', 'minute',
            'speed_rolling', 'distance_rolling', 'sensor_rolling',
            'lag_1', 'lag_2']

X = df[features]
y = df['vehicle_count']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False)

model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("MAE:", mae)
print("RMSE:", rmse)
print("R² Score:", r2)

plt.figure(figsize=(12, 6))
plt.plot(y_test.values[:200], label="Actual")
plt.plot(predictions[:200], label="Predicted")
plt.legend()
plt.title("Vehicle Count Prediction")
plt.show()
