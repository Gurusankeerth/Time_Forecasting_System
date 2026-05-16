from prophet import Prophet
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error
import logging
logging.getLogger('cmdstanpy').setLevel(logging.WARNING)

def train_and_evaluate_prophet(train_df, val_df):
    try:
        prophet_train = train_df[['Date', 'Total']].rename(columns={'Date': 'ds', 'Total': 'y'})
        prophet_val = val_df[['Date', 'Total']].rename(columns={'Date': 'ds', 'Total': 'y'})
        
        model = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
        model.fit(prophet_train)
        
        future = pd.DataFrame({'ds': prophet_val['ds']})
        forecast = model.predict(future)
        
        rmse = np.sqrt(mean_squared_error(prophet_val['y'], forecast['yhat']))
        return model, rmse, forecast['yhat'].values
    except Exception as e:
        print(f"Prophet training failed: {e}")
        return None, float('inf'), None

def forecast_prophet(model, last_date, steps=8, freq='W-MON'):
    future_dates = pd.date_range(start=last_date, periods=steps+1, freq=freq)[1:]
    future = pd.DataFrame({'ds': future_dates})
    forecast = model.predict(future)
    return forecast['yhat'].values
