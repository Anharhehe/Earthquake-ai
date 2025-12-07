#!/usr/bin/env python
# utils.py - Utility functions for earthquake prediction project

import os
import pandas as pd
import numpy as np
import joblib
import json
import logging
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("earthquake_prediction.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("earthquake_prediction")


def load_dataset(path):
    """Load a dataset from CSV file"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found: {path}")

    try:
        df = pd.read_csv(path)
        logger.info(f"Loaded dataset from {path}: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    except Exception as e:
        logger.error(f"Error loading dataset from {path}: {str(e)}")
        raise


def save_dataset(df, path):
    """Save a dataset to CSV file"""
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df.to_csv(path, index=False)
        logger.info(f"Saved dataset to {path}: {df.shape[0]} rows, {df.shape[1]} columns")
        return True
    except Exception as e:
        logger.error(f"Error saving dataset to {path}: {str(e)}")
        return False


def load_model(model_path):
    """Load a trained model from disk"""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    try:
        model = joblib.load(model_path)
        logger.info(f"Loaded model from {model_path}")
        return model
    except Exception as e:
        logger.error(f"Error loading model from {model_path}: {str(e)}")
        raise


def save_model(model, path, metadata=None, feature_list=None):
    """Save a trained model to disk and its feature list"""
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(model, path)
        logger.info(f"Saved model to {path}")

        # Save feature list if provided
        if feature_list is not None:
            feature_path = os.path.join(os.path.dirname(path), 'feature_list.pkl')
            joblib.dump(feature_list, feature_path)
            logger.info(f"Saved feature list to {feature_path}")

        # Save metadata if provided
        if metadata:
            metadata_path = os.path.splitext(path)[0] + "_metadata.json"
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=4)
            logger.info(f"Saved model metadata to {metadata_path}")

        return True
    except Exception as e:
        logger.error(f"Error saving model to {path}: {str(e)}")
        return False


def prepare_input_data(data, feature_list=None, scaler=None):
    """Prepare input data for prediction"""
    # Make a copy to avoid modifying the original
    df = data.copy()

    # Process datetime column if exists
    if 'date_time' in df.columns and not pd.api.types.is_datetime64_any_dtype(df['date_time']):
        df['date_time'] = pd.to_datetime(df['date_time'])

        # Extract time components
        df['year'] = df['date_time'].dt.year
        df['month'] = df['date_time'].dt.month
        df['day'] = df['date_time'].dt.day
        df['hour'] = df['date_time'].dt.hour

    # Create time features if they don't exist but we have month/day/hour
    if all(col in df.columns for col in ['month', 'day', 'hour']):
        # Create cyclical features
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        df['day_sin'] = np.sin(2 * np.pi * df['day'] / 31)
        df['day_cos'] = np.cos(2 * np.pi * df['day'] / 31)
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

    # Create depth category if depth exists but depth_category doesn't
    if 'depth' in df.columns and 'depth_category' not in df.columns:
        df['depth_category'] = pd.cut(
            df['depth'],
            bins=[-float('inf'), 70, 300, float('inf')],
            labels=['shallow', 'intermediate', 'deep']
        )

    # One-hot encode categorical variables
    cat_columns = df.select_dtypes(include=['object', 'category']).columns
    for col in cat_columns:
        # Skip columns that are likely identifiers
        if df[col].nunique() / len(df) < 0.1:  # Less than 10% unique values
            dummies = pd.get_dummies(df[col], prefix=col, drop_first=False)  # Changed to not drop first
            df = pd.concat([df, dummies], axis=1)

    # If we have feature list, ensure all required features are present
    if feature_list:
        # Add missing columns with default values
        for feature in feature_list:
            if feature not in df.columns:
                # For categorical dummy variables
                if '_' in feature:
                    df[feature] = 0
                else:
                    df[feature] = 0.0

        # Make sure we only include features that the model expects
        df = df[feature_list]

    # Apply scaling if scaler provided
    if scaler:
        # Only scale numeric columns that are in the DataFrame
        numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
        try:
            df[numeric_cols] = scaler.transform(df[numeric_cols])
        except Exception as e:
            logger.warning(f"Error during scaling: {str(e)}. Proceeding with unscaled features.")

    return df


def handle_missing_values(df, numeric_strategy='median', categorical_strategy='most_frequent'):
    """Handle missing values in a DataFrame"""
    # Handle numeric columns
    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
    if len(numeric_cols) > 0 and df[numeric_cols].isnull().any().any():
        imputer = SimpleImputer(strategy=numeric_strategy)
        df[numeric_cols] = imputer.fit_transform(df[numeric_cols])

    # Handle categorical columns
    cat_cols = df.select_dtypes(include=['object', 'category']).columns
    if len(cat_cols) > 0 and df[cat_cols].isnull().any().any():
        imputer = SimpleImputer(strategy=categorical_strategy)
        df[cat_cols] = imputer.fit_transform(df[cat_cols])

    return df


def scale_features(df, scaler=None, save_path=None, exclude_cols=None):
    """Scale numeric features"""
    # Make a copy to avoid modifying the original
    scaled_df = df.copy()

    # Default exclude columns
    if exclude_cols is None:
        exclude_cols = ['id', 'ID', 'date', 'time', 'Date', 'Time', 'magnitude']

    # Get numeric columns (excluding specified ones)
    numeric_cols = [col for col in scaled_df.select_dtypes(include=['float64', 'int64']).columns
                    if col not in exclude_cols]

    if len(numeric_cols) > 0:
        # Use provided scaler or create a new one
        if scaler is None:
            scaler = StandardScaler()
            scaled_df[numeric_cols] = scaler.fit_transform(scaled_df[numeric_cols])
        else:
            scaled_df[numeric_cols] = scaler.transform(scaled_df[numeric_cols])

        # Save the scaler if path provided
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            joblib.dump(scaler, save_path)
            logger.info(f"Saved scaler to {save_path}")

        return scaled_df, scaler

    return scaled_df, None


def log_metrics(metrics, model_name=None, log_file=None):
    """Log evaluation metrics"""
    if log_file is None:
        os.makedirs('results', exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = f'results/metrics_{timestamp}.txt'

    with open(log_file, 'w') as f:
        f.write(f"Earthquake Prediction Model Metrics\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        if model_name:
            f.write(f"Model: {model_name}\n")
        f.write("\n")

        for metric, value in metrics.items():
            if isinstance(value, (int, float)):
                f.write(f"{metric}: {value:.4f}\n")
            else:
                f.write(f"{metric}: {value}\n")

    logger.info(f"Logged metrics to {log_file}")
    return log_file


def get_current_datetime():
    """Get current datetime as formatted string"""
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def create_timestamp():
    """Create a timestamp string for filenames"""
    return datetime.now().strftime('%Y%m%d_%H%M%S')