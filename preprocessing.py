import pandas as pd

def load_and_preprocess(path):
    df = pd.read_csv(path)

    # Convert date/time
    df['date'] = pd.to_datetime(df['date'])
    df['hour'] = pd.to_datetime(df['time'], format='%H:%M').dt.hour

    # Feature engineering
    df['day_of_week'] = df['date'].dt.dayofweek
    df['month'] = df['date'].dt.month

    # Drop unused columns
    df = df.drop(['date', 'time'], axis=1)

    return df