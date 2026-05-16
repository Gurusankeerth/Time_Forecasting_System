import os
import pickle
import pandas as pd
from data_processor import load_and_clean_data, prepare_time_series
from feature_engineering import prepare_ml_features
from models.arima_model import train_and_evaluate_arima, forecast_arima
from models.prophet_model import train_and_evaluate_prophet, forecast_prophet
from models.xgboost_model import train_and_evaluate_xgboost

def train_and_select_best_model(df, state):
    print(f"--- Training models for {state} ---")
    state_df = df[df['State'] == state].copy()
    
    if len(state_df) < 20:
        print(f"Not enough data for {state}")
        return None, None
    
    # Train-test split (last 8 weeks as validation)
    train_size = len(state_df) - 8
    train_df = state_df.iloc[:train_size]
    val_df = state_df.iloc[train_size:]
    
    results = {}
    
    # 1. ARIMA
    print("Training ARIMA...")
    arima_model, arima_rmse, _ = train_and_evaluate_arima(train_df['Total'], val_df['Total'])
    if arima_model:
        results['ARIMA'] = {'model': arima_model, 'rmse': arima_rmse}
        
    # 2. Prophet
    print("Training Prophet...")
    prophet_model, prophet_rmse, _ = train_and_evaluate_prophet(train_df, val_df)
    if prophet_model:
        results['Prophet'] = {'model': prophet_model, 'rmse': prophet_rmse}
        
    # 3. XGBoost
    # Prepare features
    # ml_df = prepare_ml_features(state_df)
    # X_train = ml_df.iloc[:train_size].drop(columns=['Total', 'Date', 'State'])
    # y_train = ml_df.iloc[:train_size]['Total']
    # X_val = ml_df.iloc[train_size:].drop(columns=['Total', 'Date', 'State'])
    # y_val = ml_df.iloc[train_size:]['Total']
    # xgb_model, xgb_rmse, _ = train_and_evaluate_xgboost(X_train, y_train, X_val, y_val)
    # if xgb_model:
    #     results['XGBoost'] = {'model': xgb_model, 'rmse': xgb_rmse}
        
    if not results:
        return None, None
        
    # Find best model
    best_model_name = min(results, key=lambda k: results[k]['rmse'])
    best_model = results[best_model_name]['model']
    best_rmse = results[best_model_name]['rmse']
    
    print(f"Best model for {state}: {best_model_name} (RMSE: {best_rmse})")
    
    return best_model_name, best_model

def save_model(state, model_name, model):
    os.makedirs('saved_models', exist_ok=True)
    with open(f'saved_models/{state}_model.pkl', 'wb') as f:
        pickle.dump({'name': model_name, 'model': model}, f)

def main():
    df = load_and_clean_data('Forecasting Case- Study.xlsx')
    ts_df = prepare_time_series(df, freq='W-MON')
    
    states = ts_df['State'].unique()
    
    for state in states:
        best_model_name, best_model = train_and_select_best_model(ts_df, state)
        if best_model:
            # We retrain the best model on FULL data before saving
            print(f"Retraining {best_model_name} on full data for {state}...")
            state_df = ts_df[ts_df['State'] == state].copy()
            if best_model_name == 'ARIMA':
                final_model, _, _ = train_and_evaluate_arima(state_df['Total'], state_df['Total'].iloc[-1:])
            elif best_model_name == 'Prophet':
                final_model, _, _ = train_and_evaluate_prophet(state_df, state_df.iloc[-1:])
            else:
                final_model = best_model
                
            save_model(state, best_model_name, final_model)

if __name__ == "__main__":
    main()
