from statsmodels.tsa.statespace.sarimax import SARIMAX
import numpy as np
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings("ignore")

def train_and_evaluate_arima(train_series, val_series):
    try:
        model = SARIMAX(train_series, order=(1, 1, 1))
        fitted_model = model.fit(disp=False)
        
        forecast = fitted_model.forecast(steps=len(val_series))
        
        rmse = np.sqrt(mean_squared_error(val_series, forecast))
        return fitted_model, rmse, forecast.values
    except Exception as e:
        print(f"ARIMA training failed: {e}")
        return None, float('inf'), None

def forecast_arima(model, steps=8):
    return model.forecast(steps=steps).values
