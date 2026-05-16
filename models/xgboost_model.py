import xgboost as xgb
import numpy as np
from sklearn.metrics import mean_squared_error

def train_and_evaluate_xgboost(X_train, y_train, X_val, y_val):
    try:
        model = xgb.XGBRegressor(objective='reg:squarederror', n_estimators=100, learning_rate=0.1)
        model.fit(X_train, y_train)
        
        forecast = model.predict(X_val)
        rmse = np.sqrt(mean_squared_error(y_val, forecast))
        
        return model, rmse, forecast
    except Exception as e:
        print(f"XGBoost training failed: {e}")
        return None, float('inf'), None

def recursive_forecast_xgboost(model, last_known_data, steps=8):
    """
    Since XGBoost needs lag features, we must predict recursively.
    For simplicity in this implementation, if we are doing direct forecasting, 
    we would just use t-8 features. 
    Here we assume the model was trained on the lag features.
    """
    # This requires recreating the features for each step.
    # To keep the pipeline unified and avoid complex recursive feature generation,
    # we will rely on ARIMA or Prophet for actual recursive/multi-step outputs 
    # unless we implement a simpler direct forecasting approach for XGBoost.
    pass
