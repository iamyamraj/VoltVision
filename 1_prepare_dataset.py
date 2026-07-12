import pandas as pd
import numpy as np
import holidays
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline

def process_energy_data(path='./data/raw_data/energy_data/', files=None):
    # This function reads all the messy spreadsheets containing past electricity usage.
    # It cleans up any missing or broken numbers and merges them into one neat timeline.
    if files is None:
        files = ['Total Load - Day Ahead _ Actual_2015.csv',
                 'Total Load - Day Ahead _ Actual_2016.csv',
                 'Total Load - Day Ahead _ Actual_2017.csv',
                 'Total Load - Day Ahead _ Actual_2018.csv',
                 'Total Load - Day Ahead _ Actual_2019.csv']
    data_sets = [pd.read_csv(path+file) for file in files]
    
    formatted_data = []
    for d in data_sets:
        d.columns = ['time', 'day_forecast', 'actual_load']
        d['time'] = d['time'].str.split('-').apply(lambda x: x[0]).str.strip()
        datetimes = pd.to_datetime(d['time'], format='%d.%m.%Y %H:%M', errors='coerce')
        formatted_data.append(d[['day_forecast', 'actual_load']].set_index(pd.DatetimeIndex(datetimes)))
    
    data = pd.concat(formatted_data)
    for char in ['-', '--', '?']:
        data = data.replace(char, np.nan)
    data = data.astype(float).interpolate(method='linear', axis=0)
    data = data[~data.index.duplicated(keep='first')]
    return data

def get_weather_data(path='./data/raw_data/weather_data/weather_2013_2019.csv'):
    # This function opens our weather data and fixes the time zones.
    # We need this because hot or cold weather (like needing AC) makes people use more electricity!
    data = pd.read_csv(path)
    times = pd.to_datetime(data['dt'], unit='s', origin='unix')
    data['dt'] = times.dt.tz_localize('UTC').dt.tz_convert('Europe/Madrid').dt.strftime('%Y-%m-%d %H:%M:%S')
    data = data.set_index(pd.DatetimeIndex(data['dt']))
    data[['rain_1h', 'rain_3h', 'snow_3h']] = data[['rain_1h', 'rain_3h', 'snow_3h']].fillna(0)
    return data

def get_days_dummies(start='2015-01-01', stop='2019-08-25', frequency='h'):
    # This function figures out what day of the week it is and checks for national holidays.
    # This helps the AI understand that factories and schools are closed on Sundays and holidays!
    dates = pd.date_range(start=start, end=stop, freq=frequency)
    days = pd.DataFrame(list(dates.weekday), index=dates, columns=['weekday_id'])
    days = pd.get_dummies(days['weekday_id']).astype(float)
    days.columns = ['mon', 'tue', 'wed', 'thur', 'fri', 'sat', 'sun']
    
    # NEW: HOLIDAY DETECTION
    # Uses Spanish dates as this dataset monitors Spain's electrical grid
    es_holidays = holidays.ES(years=range(2015, 2020))
    days['is_holiday'] = [1.0 if date in es_holidays else 0.0 for date in dates.date]
    
    return days

def build_dataset():
    # This is the master function for preparing data! 
    # It takes the cleaned electricity, weather, and holiday data, and creates one big, 
    # perfect spreadsheet that our AI can easily read.
    print("Loading and cleaning raw data...")
    energy_data = process_energy_data()
    weather_data = get_weather_data()
    
    # Align data
    weather_data = weather_data[~weather_data.index.duplicated(keep='first')].sort_index()['2015-01-01':'2019-08-25']
    energy_data = energy_data[~energy_data.index.duplicated(keep='first')].sort_index()['2015-01-01':'2019-08-25']
    
    data_comb = pd.concat([energy_data['actual_load'], weather_data], axis=1)

    print("Generating PCA features from weather...")
    minmax = MinMaxScaler()
    pca = PCA(n_components=2)
    pca_pipe = make_pipeline(pca, minmax)

    weather_cols = ['temp','pressure','wind_speed','rain_1h','rain_3h','snow_3h']
    data_weather = data_comb[weather_cols].interpolate(method='linear')
    
    pca_weather = pca_pipe.fit_transform(data_weather)
    pca_weather_df = pd.DataFrame(pca_weather, index=data_weather.index, columns=['pca1', 'pca2'])

    print("Generating Calendar Day variables...")
    days_df = get_days_dummies(start='2015-01-01', stop='2019-08-25', frequency='h')

    all_data = pd.concat([data_comb['actual_load'], pca_weather_df, days_df], axis=1)

    output_path = './data/lstm/nn_dataset_2015_2018.csv'
    all_data.to_csv(output_path)
    print(f"Successfully compiled Neural Network dataset to: {output_path}")

if __name__ == '__main__':
    build_dataset()
