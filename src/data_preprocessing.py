#!/usr/bin/env python
# data_preprocessing.py - Preprocesses raw earthquake data for prediction model

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
import joblib


def load_raw_data(data_dir='data/raw', filename=None):
    """Load raw earthquake data from specified directory"""
    if filename:
        data_path = os.path.join(data_dir, filename)
        if os.path.exists(data_path):
            return pd.read_csv(data_path)
        else:
            raise FileNotFoundError(f"Data file not found: {data_path}")

    # If no specific file, try to find CSV files in the directory
    csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")

    # Load the first CSV file found
    data_path = os.path.join(data_dir, csv_files[0])
    print(f"Loading data from {data_path}")
    return pd.read_csv(data_path)


def clean_data(df):
    """Clean the raw earthquake data"""
    # Make a copy to avoid modifying the original
    cleaned_df = df.copy()

    # Convert timestamp to datetime if it exists
    date_cols = [col for col in cleaned_df.columns if any(x in col.lower() for x in ['date', 'time'])]
    for col in date_cols:
        try:
            cleaned_df[col] = pd.to_datetime(cleaned_df[col])
        except:
            pass

    # Extract time features if date_time exists
    if 'date_time' in cleaned_df.columns:
        cleaned_df['year'] = cleaned_df['date_time'].dt.year
        cleaned_df['month'] = cleaned_df['date_time'].dt.month
        cleaned_df['day'] = cleaned_df['date_time'].dt.day
        cleaned_df['hour'] = cleaned_df['date_time'].dt.hour

        # Create cyclical features for time components
        cleaned_df['month_sin'] = np.sin(2 * np.pi * cleaned_df['month'] / 12)
        cleaned_df['month_cos'] = np.cos(2 * np.pi * cleaned_df['month'] / 12)
        cleaned_df['day_sin'] = np.sin(2 * np.pi * cleaned_df['day'] / 31)
        cleaned_df['day_cos'] = np.cos(2 * np.pi * cleaned_df['day'] / 31)
        cleaned_df['hour_sin'] = np.sin(2 * np.pi * cleaned_df['hour'] / 24)
        cleaned_df['hour_cos'] = np.cos(2 * np.pi * cleaned_df['hour'] / 24)

    # Handle missing values in numeric columns
    numeric_cols = cleaned_df.select_dtypes(include=['float64', 'int64']).columns
    if numeric_cols.any():
        imputer = SimpleImputer(strategy='median')
        cleaned_df[numeric_cols] = imputer.fit_transform(cleaned_df[numeric_cols])

    # Create depth categories if depth exists
    if 'depth' in cleaned_df.columns:
        cleaned_df['depth_category'] = pd.cut(
            cleaned_df['depth'],
            bins=[cleaned_df['depth'].min() - 1, 70, 300, cleaned_df['depth'].max() + 1],
            labels=['shallow', 'intermediate', 'deep']
        )

    return cleaned_df


def encode_categorical_features(df):
    """Encode categorical features"""
    processed_df = df.copy()

    # Identify categorical columns
    categorical_cols = processed_df.select_dtypes(include=['object', 'category']).columns

    if len(categorical_cols) > 0:
        # For each categorical column, create dummy variables
        for col in categorical_cols:
            # Skip columns that likely contain unique identifiers or text data
            if processed_df[col].nunique() / len(processed_df) < 0.1:  # Less than 10% unique values
                dummies = pd.get_dummies(processed_df[col], prefix=col, drop_first=True)
                processed_df = pd.concat([processed_df, dummies], axis=1)
            else:
                print(f"Skipping one-hot encoding for column {col} (too many unique values)")

    return processed_df


def scale_numeric_features(df, save_scaler=True):
    """Scale numeric features using StandardScaler"""
    processed_df = df.copy()

    # Identify numeric columns (exclude ID columns, dates)
    exclude_patterns = ['id', 'ID', 'date', 'time', 'Date', 'Time']
    numeric_cols = [
        col for col in processed_df.select_dtypes(include=['float64', 'int64']).columns
        if not any(pattern in col for pattern in exclude_patterns)
    ]

    if len(numeric_cols) > 0:
        scaler = StandardScaler()
        processed_df[numeric_cols] = scaler.fit_transform(processed_df[numeric_cols])

        # Save the scaler for future use
        if save_scaler:
            os.makedirs('models/saved_model', exist_ok=True)
            joblib.dump(scaler, 'models/saved_model/scaler.pkl')
            print("Saved scaler to models/saved_model/scaler.pkl")

    return processed_df


def preprocess_data(input_dir='data/raw', output_dir='data/processed', filename=None):
    """Main function to preprocess earthquake data"""
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Load raw data
    df = load_raw_data(input_dir, filename)
    print(f"Loaded raw data: {df.shape[0]} rows, {df.shape[1]} columns")

    # Preprocess the data
    cleaned_df = clean_data(df)
    print("Data cleaned")

    encoded_df = encode_categorical_features(cleaned_df)
    print("Categorical features encoded")

    processed_df = scale_numeric_features(encoded_df)
    print("Numeric features scaled")

    # Save the processed data
    output_path = os.path.join(output_dir, "processed_earthquake_data.csv")
    processed_df.to_csv(output_path, index=False)
    print(f"Preprocessed data saved to {output_path}")

    # Save column information for future reference
    column_info = {
        'original_columns': list(df.columns),
        'processed_columns': list(processed_df.columns),
        'numeric_columns': list(processed_df.select_dtypes(include=['float64', 'int64']).columns),
        'categorical_columns': list(processed_df.select_dtypes(include=['object', 'category']).columns)
    }

    column_info_path = os.path.join(output_dir, "column_info.pkl")
    joblib.dump(column_info, column_info_path)
    print(f"Column information saved to {column_info_path}")

    return processed_df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Preprocess raw earthquake data")
    parser.add_argument('--input-dir', type=str, default='data/raw',
                        help='Directory containing raw data files')
    parser.add_argument('--output-dir', type=str, default='data/processed',
                        help='Directory to save processed data')
    parser.add_argument('--filename', type=str, default=None,
                        help='Specific filename to process (optional)')

    args = parser.parse_args()

    preprocess_data(args.input_dir, args.output_dir, args.filename)