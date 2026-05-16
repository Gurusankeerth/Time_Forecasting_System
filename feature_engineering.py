import pandas as pd
import numpy as np

def create_time_features(df):
    """Create basic time-based features from the Date column."""
    df = df.copy()
    df['Month'] = df['Date'].dt.month
    df['WeekOfYear'] = df['Date'].dt.isocalendar().week.astype(int)
    # df['Quarter'] = df['Date'].dt.quarter
    return df

def create_lag_features(df, target_col='Total', lags=[1, 2, 4, 8]):
    """Create lag features for the target column."""
    df = df.copy()
    for lag in lags:
        df[f'{target_col}_lag_{lag}'] = df.groupby('State')[target_col].shift(lag)
    return df

def create_rolling_features(df, target_col='Total', windows=[4, 8]):
    """Create rolling mean and std features."""
    df = df.copy()
    for window in windows:
        df[f'{target_col}_roll_mean_{window}'] = df.groupby('State')[target_col].shift(1).rolling(window=window).mean()
        df[f'{target_col}_roll_std_{window}'] = df.groupby('State')[target_col].shift(1).rolling(window=window).std()
    return df

def prepare_ml_features(df, target_col='Total'):
    """Apply all feature engineering and drop NA values created by lags."""
    print("Generating ML features...")
    df = create_time_features(df)
    df = create_lag_features(df, target_col=target_col)
    df = create_rolling_features(df, target_col=target_col)
    
    # Drop NaNs caused by lagging/rolling
    df.dropna(inplace=True)
    df.reset_index(drop=True, inplace=True)
    print(f"Feature engineering complete. Shape: {df.shape}")
    return df

if __name__ == "__main__":
    from data_processor import load_and_clean_data, prepare_time_series
    
    df = load_and_clean_data('Forecasting Case- Study.xlsx')
    ts_df = prepare_time_series(df, freq='W-MON')
    
    ml_df = prepare_ml_features(ts_df)
    print(ml_df.head())
    print("Columns:", ml_df.columns.tolist())
