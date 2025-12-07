"""
Earthquake Prediction Model Definition

This module defines the machine learning model architecture for the earthquake prediction project.
The model is designed to predict earthquake magnitudes based on geographical and historical data.
"""

import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import xgboost as XGBRegressor
import joblib
import os


def create_model(model_type='random_forest', params=None):
    """
    Create and return a compiled model for earthquake prediction.

    Parameters:
    -----------
    model_type : str, default='random_forest'
        The type of model to create. Options include:
        - 'random_forest': Random Forest Regressor
        - 'gradient_boosting': Gradient Boosting Regressor
        - 'xgboost': XGBoost Regressor
        - 'ridge': Ridge Regression

    params : dict, optional
        Parameters to pass to the model. If None, default parameters are used.

    Returns:
    --------
    sklearn.pipeline.Pipeline
        A scikit-learn pipeline that includes preprocessing and the model.
    """
    # Default parameters for each model type
    default_params = {
        'random_forest': {
            'n_estimators': 200,
            'max_depth': 20,
            'min_samples_split': 5,
            'min_samples_leaf': 2,
            'random_state': 42
        },
        'gradient_boosting': {
            'n_estimators': 200,
            'learning_rate': 0.1,
            'max_depth': 5,
            'random_state': 42
        },
        'xgboost': {
            'n_estimators': 200,
            'learning_rate': 0.1,
            'max_depth': 5,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': 42
        },
        'ridge': {
            'alpha': 1.0,
            'random_state': 42
        }
    }

    # Use provided parameters or defaults
    model_params = params if params is not None else default_params.get(model_type, {})

    # Define the model based on the specified type
    if model_type == 'random_forest':
        model = RandomForestRegressor(**model_params)
    elif model_type == 'gradient_boosting':
        model = GradientBoostingRegressor(**model_params)
    elif model_type == 'xgboost':
        model = XGBRegressor.XGBRegressor(**model_params)
    elif model_type == 'ridge':
        model = Ridge(**model_params)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    return model


def create_preprocessing_pipeline(numeric_features, categorical_features):
    """
    Create a preprocessing pipeline for the earthquake data.

    Parameters:
    -----------
    numeric_features : list
        List of numeric feature column names.
    categorical_features : list
        List of categorical feature column names.

    Returns:
    --------
    sklearn.compose.ColumnTransformer
        A preprocessor that handles numeric and categorical features.
    """
    # Create transformers for numeric and categorical features
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    # Combine transformers in a column transformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    return preprocessor


def create_full_pipeline(numeric_features, categorical_features, model_type='random_forest', params=None):
    """
    Create a full pipeline that includes preprocessing and the model.

    Parameters:
    -----------
    numeric_features : list
        List of numeric feature column names.
    categorical_features : list
        List of categorical feature column names.
    model_type : str, default='random_forest'
        The type of model to create.
    params : dict, optional
        Parameters to pass to the model.

    Returns:
    --------
    sklearn.pipeline.Pipeline
        A complete pipeline ready for training.
    """
    # Create preprocessor
    preprocessor = create_preprocessing_pipeline(numeric_features, categorical_features)

    # Create model
    model = create_model(model_type, params)

    # Create full pipeline
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', model)
    ])

    return pipeline


def load_model(model_path):
    """
    Load a trained model from disk.

    Parameters:
    -----------
    model_path : str
        Path to the saved model file.

    Returns:
    --------
    sklearn.pipeline.Pipeline
        The loaded model pipeline.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    try:
        model = joblib.load(model_path)
        return model
    except Exception as e:
        raise Exception(f"Error loading model: {str(e)}")


def save_model(model, model_path, metadata=None):
    """
    Save a trained model to disk.

    Parameters:
    -----------
    model : sklearn.pipeline.Pipeline
        The trained model pipeline to save.
    model_path : str
        Path where the model will be saved.
    metadata : dict, optional
        Additional metadata to save with the model.

    Returns:
    --------
    bool
        True if the model was saved successfully.
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(model_path), exist_ok=True)

    try:
        # Save the model
        joblib.dump(model, model_path)

        # Save metadata if provided
        if metadata:
            metadata_path = os.path.splitext(model_path)[0] + "_metadata.joblib"
            joblib.dump(metadata, metadata_path)

        return True
    except Exception as e:
        print(f"Error saving model: {str(e)}")
        return False


if __name__ == "__main__":
    # Example usage
    print("Earthquake prediction model module")
    print("Available model types:")
    print("- random_forest")
    print("- gradient_boosting")
    print("- xgboost")
    print("- ridge")


