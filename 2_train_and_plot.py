import numpy as np
import pandas as pd
import json
import codecs
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
import warnings
import os

warnings.filterwarnings("ignore")

def split_sequences(sequences, n_steps, extra_lag=False, long_lag_step=7, max_step=30, idx=0, multivar=False):
    # This function chops our big timeline of data into small overlapping windows (like a flipbook).
    # This allows the AI to look at the past few days to guess what will happen tomorrow!
    if not extra_lag:
        max_step = n_steps
        n_steps += 1
        
    X, y = [], []
    for i in range(len(sequences)):
        end_ix = i + max_step
        slices = [x for x in range(end_ix-1, end_ix-n_steps, -1)] + [y for y in range(end_ix-n_steps, i, -long_lag_step)]
        slices = list(reversed(slices))
        
        if end_ix > len(sequences) - 1:
            break

        X.append(sequences[slices, :])
        y.append(sequences[end_ix, :])
        
    X = np.array(X)
    y = np.array(y)
    
    if multivar:
        y = y[:, idx]
    
    return X, y

def lstm_multi_in_parallel_out(n_lags, n_hours, cells=50, learning_rate=5e-3):
    # This physically builds the Deep Learning AI brain (the LSTM Neural Network).
    # It sets up the 'neurons' the AI uses to remember past data and learn patterns.
    model = tf.keras.models.Sequential([
        tf.keras.layers.LSTM(cells, activation='relu', return_sequences=True, input_shape=(n_lags, n_hours)),
        tf.keras.layers.LSTM(int(cells/2), activation='relu'),
        tf.keras.layers.Dense(n_hours)
    ])
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(optimizer=optimizer, loss='mae')
    return model

def get_lstm_multivariable_data(start, stop, n_lags=2, extra_lag=False, long_lag_step=7, max_lookback=30):
    # This loads our clean dataset and shrinks all the numbers to be between 0 and 1.
    # We do this because AI algorithms learn much faster and better with smaller numbers!
    all_data = pd.read_csv('./data/lstm/nn_dataset_2015_2018.csv', parse_dates=True, index_col=0)
    data = all_data[start:stop].copy()
    
    # Scale Actual Load
    energy = data['actual_load'].values.reshape(-1, 1)
    scaler = MinMaxScaler().fit(energy)
    data['actual_load'] = scaler.transform(energy)
    
    # Drop timestamp features as they are no longer required for flattening
    data = data.drop(columns=['year', 'month', 'day', 'hours'], errors='ignore')
    
    # Restructure from 2D continuous hours into 3D (days, features, hours)
    n_days = len(data) // 24
    data = data.iloc[:n_days * 24]
    
    # Fast Native NumPy reshaping replaces the old heavy for-loop logic
    hours_stacked = data.values.reshape(n_days, 24, data.shape[1]).transpose(0, 2, 1)
    
    X_4d, y = split_sequences(hours_stacked, n_lags, extra_lag=extra_lag, 
                              long_lag_step=long_lag_step, max_step=max_lookback, 
                              idx=0, multivar=True)
                              
    # Flatten the 2nd and 3rd dimensions for LSTM input (time_steps * features, hours)
    X = X_4d.reshape(X_4d.shape[0], -1, X_4d.shape[-1])
    return X, y, scaler

def run_multi_var_lstm_pipe(n_lags=2, n_crossvals=2, epochs=5, lr=1e-3, extra_lag=False, long_lag_step=7, max_lookback=30, period_start='2017-01-01', period_end='2017-12-31'):
    # This function manages the entire AI training workflow.
    # It feeds data into the AI, waits for it to learn, and then checks how accurate its guesses are!
    X_multi, y_multi, scaler = get_lstm_multivariable_data(
        start=period_start, stop=period_end, n_lags=n_lags, extra_lag=extra_lag, 
        long_lag_step=long_lag_step, max_lookback=max_lookback
    )

    n_features = X_multi.shape[1]
    n_hours = 24
    tscv = TimeSeriesSplit(n_splits=n_crossvals)
    predictions, actuals = [], []

    for train, test in tscv.split(X_multi, y_multi):
        model = lstm_multi_in_parallel_out(n_features, n_hours, learning_rate=lr)
        model.fit(X_multi[train], y_multi[train], epochs=epochs, verbose=0, shuffle=False)
        
        predict = model.predict(X_multi[test], verbose=1)
        
        predictions.append(scaler.inverse_transform(predict))
        actuals.append(scaler.inverse_transform(y_multi[test].copy()))

    predictions = np.array(predictions)
    actuals = np.array(actuals)

    # Print Validation Metrics
    maes = [mean_absolute_error(act, pred) for act, pred in zip(actuals, predictions)]
    mapes = [np.mean(np.abs((act - pred) / act)) * 100 for act, pred in zip(actuals, predictions)]
    print(f"Mean Cross-Validation MAE: {np.mean(maes):.2f}, MAPE: {np.mean(mapes):.2f}%")

    return predictions, actuals, model

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="LSTM Electricity Demand Forecaster")
    parser.add_argument("--start", type=str, default="2017-01-01", help="Start Date to sequence block in YYYY-MM-DD")
    parser.add_argument("--stop", type=str, default="2017-12-31", help="End Date to capture sequential block in YYYY-MM-DD")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning Rate for generic Adam optimizer")
    args = parser.parse_args()

    print(f'Running Univariate Cross-Validation LSTM ({args.start} to {args.stop}), {args.epochs} epochs...')
    predictions, actuals, model = run_multi_var_lstm_pipe(
        n_lags=2, n_crossvals=2, epochs=args.epochs, lr=args.lr, 
        period_start=args.start, period_end=args.stop
    )

    print('Saving outputs to JSON and saving best Model locally...')
    os.makedirs("./results/lstm/multivariate", exist_ok=True)
    json_preds = "./results/lstm/multivariate/prediction.json" 
    json_actual = "./results/lstm/multivariate/actuals.json"
    
    # Save the Neural Network logic mapping
    model.save("./results/lstm/multivariate/lstm_model.h5")
    
    # Save text dumps
    json.dump(predictions.tolist(), codecs.open(json_preds, 'w', encoding='utf-8'), sort_keys=True, indent=4)
    json.dump(actuals.tolist(), codecs.open(json_actual, 'w', encoding='utf-8'), sort_keys=True, indent=4)
    
    print(f'Saved JSONs at {json_preds}')
