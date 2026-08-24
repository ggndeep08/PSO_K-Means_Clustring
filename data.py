import pandas as pd


def load_data(path):
    df = pd.read_csv(path)
    return df


def select_features(df):
    from sklearn.preprocessing import StandardScaler

    X = df[['Annual Income (k$)', 'Spending Score (1-100)']]
    X = X.fillna(X.mean())

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, scaler, X.values   