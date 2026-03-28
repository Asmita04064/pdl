import pandas as pd
from sklearn.preprocessing import StandardScaler

def load_data(path):
    df = pd.read_csv(path)
    return df

def preprocess(df):
    """
    Cleans the heart disease dataset, performs imputation, OHE, and scaling.
    Returns:
    - X_scaled: Numpy array of features
    - y_values: Numpy array of targets
    - feature_names: List of strings (feature names)
    """
    # Create target (heart disease is present if num > 0)
    y = (df["num"] > 0).astype(int)
    
    # Drop target and metadata columns
    X = df.drop(columns=["num", "id", "dataset"], errors="ignore")
    
    # Impute missing values
    for col in X.columns:
        if X[col].dtype == 'object' or X[col].dtype == 'bool':
            X[col] = X[col].fillna(X[col].mode()[0])
        else:
            X[col] = X[col].fillna(X[col].mean())
            
    # One-hot encode categoricals
    X_encoded = pd.get_dummies(X, drop_first=True)
    feature_names = X_encoded.columns.tolist()
    
    # Scale numerical features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_encoded)

    return X_scaled, y.values, feature_names