import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler

def load_data(filepath):
    """Loads the dataset from the given filepath."""
    return pd.read_csv(filepath)

def clean_data(df):
    """Handles missing values and duplicates."""
    df = df.drop_duplicates()
    
    # Fill missing values if any
    if df.isnull().sum().any():
        df = df.fillna({
            'Product_Category': 'Unknown',
            'Discount_Applied': 0,
        })
        
        # For numeric columns, fill with median
        num_cols = df.select_dtypes(include=[np.number]).columns
        df[num_cols] = df[num_cols].fillna(df[num_cols].median())
        
    return df

def feature_engineering(df):
    """Calculates RFM and other behavioral metrics."""
    
    df['Transaction_Date'] = pd.to_datetime(df['Transaction_Date'])
    
    # Aggregate transaction level data to customer level
    max_date = df['Transaction_Date'].max() + pd.Timedelta(days=1)
    
    customer_features = df.groupby('Customer_ID').agg(
        Recency=('Transaction_Date', lambda x: (max_date - x.max()).days),
        Frequency=('Transaction_ID', 'nunique'),
        Monetary=('Total_Amount', 'sum'),
        Avg_Order_Value=('Total_Amount', 'mean'),
        Age=('Age', 'first'),
        Interaction_Score=('Interaction_Score', 'first'),
        Support_Calls=('Support_Calls', 'first'),
        Churn=('Churn', 'first')
    ).reset_index()
    
    # Customer Lifetime Value (CLV) Proxy
    # CLV = (Average Order Value) x (Purchase Frequency) x (Average Customer Lifespan)
    # Using a simplified CLV based on total monetary value and age in the system
    customer_features['CLV'] = customer_features['Monetary'] * (customer_features['Frequency'] / max(1, customer_features['Frequency'].median()))
    
    return customer_features

def scale_features(df, features_to_scale):
    """Scales specified features using StandardScaler."""
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(df[features_to_scale])
    
    df_scaled = pd.DataFrame(scaled_features, columns=features_to_scale)
    
    return df_scaled, scaler

def preprocess_pipeline(filepath):
    """Runs the complete preprocessing pipeline."""
    raw_data = load_data(filepath)
    cleaned_data = clean_data(raw_data)
    customer_data = feature_engineering(cleaned_data)
    
    # Features for clustering/modeling
    features = ['Recency', 'Frequency', 'Monetary', 'Avg_Order_Value', 
                'Age', 'Interaction_Score', 'Support_Calls', 'CLV']
                
    scaled_data, scaler = scale_features(customer_data, features)
    
    return raw_data, customer_data, scaled_data, scaler
