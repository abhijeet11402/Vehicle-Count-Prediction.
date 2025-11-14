# Vehicle Count Prediction From Sensor Data

This project predicts real-time **vehicle count** using simulated or
real sensor data such as speed, distance, sensor voltage, and lane
information.

## 🚗 Project Overview

The goal is to estimate the number of vehicles passing through a lane
based on traffic sensor readings. This project aligns with automotive
sensor and traffic analysis use cases.

## 📁 Features Implemented

-   Synthetic sensor data generation
-   Data preprocessing and cleaning
-   Feature engineering (rolling averages, lag features, timestamp
    features)
-   Model training using Random Forest Regressor
-   Visualization of predictions vs actual values
-   Evaluation using MAE, RMSE, and R² score

## 🛠 Technologies Used

-   Python
-   NumPy
-   Pandas
-   Scikit-Learn
-   Matplotlib

## 📦 How to Run

1.  Install required libraries:

        pip install numpy pandas scikit-learn matplotlib

2.  Run the Python file:

        python vehicle_count_prediction_project.py

## 📊 Output

The program shows: - Accuracy metrics (MAE, RMSE, R²) - Graph comparing
actual vs predicted vehicle count

## 📘 Use Cases

-   Traffic monitoring systems
-   Intelligent Transportation Systems (ITS)
-   Automotive sensor fusion
-   Smart city analytics

## 📄 Author

Project generated with assistance from ChatGPT.
