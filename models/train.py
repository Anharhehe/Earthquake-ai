"""
Earthquake Prediction Model Training Script

This script loads preprocessed earthquake data, trains the prediction model,
evaluates its performance, and saves the trained model for future use.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import time
import json
from datetime import datetime
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Import our model module
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.model import create_full_pipeline, save_model


def load_data(data_path):
    """
    Load the preprocessed earthquake data.

    Parameters:
    -----------
    data_path : str
        Path to the preprocessed data file.

    Returns:
    --------
    pandas.DataFrame
        The loaded data.
    """
    print(f"Loading data from {data_path}...")
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")

    try:
        df = pd.read_csv(data_path)
        print(f"Loaded {df.shape[0]} records with {df.shape[1]} features.")
        return df
    except Exception as e:
        raise Exception(f"Error loading data: {str(e)}")


def prepare_features_and_target(df, target_column='magnitude', exclude_columns=None):
    """
    Prepare the features and target variable for modeling.

    Parameters:
    -----------
    df : pandas.DataFrame
        The input dataframe.
    target_column : str, default='magnitude'
        The name of the target column.
    exclude_columns : list, optional
        Columns to exclude from the features.

    Returns:
    --------
    X : pandas.DataFrame
        The feature matrix.
    y : pandas.Series
        The target variable.
    numeric_features : list
        The names of numeric features.
    categorical_features : list
        The names of categorical features.
    """
    if exclude_columns is None:
        exclude_columns = [
            target_column,
            'title',
            'date_time',
            'location'
        ]

    print("Preparing features and target...")

    # Make sure date_time is datetime if present
    if 'date_time' in df.columns and not pd.api.types.is_datetime64_any_dtype(df['date_time']):
        df['date_time'] = pd.to_datetime(df['date_time'])

    # Extract time features if date_time exists and time components don't
    time_components = ['year', 'month', 'day', 'hour']
    if 'date_time' in df.columns:
        for comp in time_components:
            if comp not in df.columns:
                df[comp] = getattr(df['date_time'].dt, comp)

        # Create cyclical features
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        df['day_sin'] = np.sin(2 * np.pi * df['day'] / 31)
        df['day_cos'] = np.cos(2 * np.pi * df['day'] / 31)
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

    # Create depth categories if depth exists
    if 'depth' in df.columns and 'depth_category' not in df.columns:
        df['depth_category'] = pd.cut(
            df['depth'],
            bins=[df['depth'].min() - 1, 70, 300, df['depth'].max() + 1],
            labels=['shallow', 'intermediate', 'deep']
        )

    # Select features
    feature_columns = [col for col in df.columns if col not in exclude_columns]

    # Create X and y
    X = df[feature_columns]
    y = df[target_column]

    # Identify numeric and categorical features
    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()

    print(
        f"Selected {len(feature_columns)} features ({len(numeric_features)} numeric, {len(categorical_features)} categorical)")
    print(f"Target variable: {target_column} with {y.shape[0]} values")

    return X, y, numeric_features, categorical_features


def train_model(X, y, numeric_features, categorical_features, model_type='random_forest',
                params=None, test_size=0.2, random_state=42, tune_hyperparams=False):
    """
    Train the earthquake prediction model.

    Parameters:
    -----------
    X : pandas.DataFrame
        The feature matrix.
    y : pandas.Series
        The target variable.
    numeric_features : list
        The names of numeric features.
    categorical_features : list
        The names of categorical features.
    model_type : str, default='random_forest'
        The type of model to create.
    params : dict, optional
        Parameters to pass to the model.
    test_size : float, default=0.2
        The proportion of the data to use for testing.
    random_state : int, default=42
        Random state for reproducibility.
    tune_hyperparams : bool, default=False
        Whether to perform hyperparameter tuning.

    Returns:
    --------
    model : sklearn.pipeline.Pipeline
        The trained model.
    metrics : dict
        Evaluation metrics.
    """
    # Split the data
    print(f"Splitting data into training ({1 - test_size:.0%}) and testing ({test_size:.0%}) sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    # Create the model pipeline
    print(f"Creating {model_type} model pipeline...")
    pipeline = create_full_pipeline(numeric_features, categorical_features, model_type, params)

    # Hyperparameter tuning if requested
    if tune_hyperparams:
        print("Performing hyperparameter tuning...")

        # Define parameter grids for different models
        param_grids = {
            'random_forest': {
                'model__n_estimators': [100, 200],
                'model__max_depth': [10, 20, None],
                'model__min_samples_split': [2, 5, 10],
                'model__min_samples_leaf': [1, 2, 4]
            },
            'gradient_boosting': {
                'model__n_estimators': [100, 200],
                'model__learning_rate': [0.01, 0.1, 0.2],
                'model__max_depth': [3, 5, 7]
            },
            'xgboost': {
                'model__n_estimators': [100, 200],
                'model__learning_rate': [0.01, 0.1, 0.2],
                'model__max_depth': [3, 5, 7],
                'model__subsample': [0.8, 1.0],
                'model__colsample_bytree': [0.8, 1.0]
            },
            'ridge': {
                'model__alpha': [0.1, 1.0, 10.0]
            }
        }

        # Get the parameter grid for the selected model
        param_grid = param_grids.get(model_type, {})

        if param_grid:
            # Set up the grid search
            grid_search = GridSearchCV(
                pipeline,
                param_grid,
                cv=5,
                scoring='neg_root_mean_squared_error',
                n_jobs=-1,
                verbose=1
            )

            # Train with grid search
            start_time = time.time()
            grid_search.fit(X_train, y_train)
            train_time = time.time() - start_time

            # Get best model and parameters
            pipeline = grid_search.best_estimator_
            best_params = grid_search.best_params_
            print(f"Best parameters: {best_params}")
        else:
            print(f"No hyperparameter grid defined for {model_type}, skipping tuning.")
            # Train without grid search
            start_time = time.time()
            pipeline.fit(X_train, y_train)
            train_time = time.time() - start_time
    else:
        # Train without grid search
        start_time = time.time()
        pipeline.fit(X_train, y_train)
        train_time = time.time() - start_time

    print(f"Training completed in {train_time:.2f} seconds")

    # Evaluate the model
    print("Evaluating model performance...")

    # Make predictions
    y_pred_train = pipeline.predict(X_train)
    y_pred_test = pipeline.predict(X_test)

    # Calculate metrics
    metrics = {
        'train_rmse': np.sqrt(mean_squared_error(y_train, y_pred_train)),
        'test_rmse': np.sqrt(mean_squared_error(y_test, y_pred_test)),
        'train_mae': mean_absolute_error(y_train, y_pred_train),
        'test_mae': mean_absolute_error(y_test, y_pred_test),
        'train_r2': r2_score(y_train, y_pred_train),
        'test_r2': r2_score(y_test, y_pred_test),
        'training_time_seconds': train_time
    }

    # Print metrics
    print(f"Training RMSE: {metrics['train_rmse']:.4f}")
    print(f"Testing RMSE: {metrics['test_rmse']:.4f}")
    print(f"Training R²: {metrics['train_r2']:.4f}")
    print(f"Testing R²: {metrics['test_r2']:.4f}")

    # Plot actual vs predicted
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, y_pred_test, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.xlabel('Actual')
    plt.ylabel('Predicted')
    plt.title(f'Actual vs Predicted - {model_type.replace("_", " ").title()}')
    plt.grid(True, alpha=0.3)

    # Save the plot
    os.makedirs('results', exist_ok=True)
    plt.savefig(f'results/{model_type}_actual_vs_predicted.png')
    plt.close()

    return pipeline, metrics


def save_results(metrics, model_type, results_dir='results'):
    """
    Save the evaluation metrics to a file.

    Parameters:
    -----------
    metrics : dict
        The evaluation metrics.
    model_type : str
        The type of model used.
    results_dir : str, default='results'
        Directory to save results.
    """
    # Create results directory if it doesn't exist
    os.makedirs(results_dir, exist_ok=True)

    # Save metrics to a text file
    metrics_path = os.path.join(results_dir, 'evaluation_metrics.txt')
    with open(metrics_path, 'w') as f:
        f.write(f"Earthquake Prediction Model Evaluation - {model_type}\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("Metrics:\n")
        f.write(f"Training RMSE: {metrics['train_rmse']:.4f}\n")
        f.write(f"Testing RMSE: {metrics['test_rmse']:.4f}\n")
        f.write(f"Training MAE: {metrics['train_mae']:.4f}\n")
        f.write(f"Testing MAE: {metrics['test_mae']:.4f}\n")
        f.write(f"Training R²: {metrics['train_r2']:.4f}\n")
        f.write(f"Testing R²: {metrics['test_r2']:.4f}\n")
        f.write(f"Training Time: {metrics['training_time_seconds']:.2f} seconds\n")

    print(f"Metrics saved to {metrics_path}")

    # Save metrics to JSON for programmatic access
    json_path = os.path.join(results_dir, 'evaluation_metrics.json')
    with open(json_path, 'w') as f:
        json.dump(metrics, f, indent=4)

    print(f"Metrics also saved to {json_path}")


def main(data_path=None, model_type='random_forest', target_column='magnitude',
         model_save_path=None, tune_hyperparams=False):
    """
    Main function to run the training pipeline.

    Parameters:
    -----------
    data_path : str, optional
        Path to the preprocessed data file. If None, use default path.
    model_type : str, default='random_forest'
        The type of model to create.
    target_column : str, default='magnitude'
        The name of the target column.
    model_save_path : str, optional
        Path to save the trained model. If None, use default path.
    tune_hyperparams : bool, default=False
        Whether to perform hyperparameter tuning.
    """
    # Set default paths if not provided
    if data_path is None:
        data_path = os.path.join('data', 'processed', 'processed_earthquake_data.csv')

    if model_save_path is None:
        model_save_path = os.path.join('models', 'saved_model', f'{model_type}_model.pkl')

    # Load the data
    df = load_data(data_path)

    # Prepare features and target
    X, y, numeric_features, categorical_features = prepare_features_and_target(df, target_column)

    # Train the model
    model, metrics = train_model(
        X, y, numeric_features, categorical_features,
        model_type=model_type, tune_hyperparams=tune_hyperparams
    )

    # Save the model
    print(f"Saving model to {model_save_path}...")
    metadata = {
        'model_type': model_type,
        'features': {
            'numeric': numeric_features,
            'categorical': categorical_features
        },
        'target': target_column,
        'metrics': metrics,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    success = save_model(model, model_save_path, metadata)

    if success:
        print(f"Model saved successfully to {model_save_path}")

        # Save feature list for future use
        features_path = os.path.join('models', 'saved_model', 'feature_list.pkl')
        joblib.dump(numeric_features + categorical_features, features_path)
        print(f"Feature list saved to {features_path}")
    else:
        print("Failed to save model")

    # Save evaluation results
    save_results(metrics, model_type)

    print("\nTraining process completed successfully!")
    print(f"Model: {model_type}")
    print(f"Test RMSE: {metrics['test_rmse']:.4f}")
    print(f"Test R²: {metrics['test_r2']:.4f}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Train earthquake prediction model')
    parser.add_argument('--data-path', type=str,
                        help='Path to preprocessed data file')
    parser.add_argument('--model-type', type=str, default='random_forest',
                        choices=['random_forest', 'gradient_boosting', 'xgboost', 'ridge'],
                        help='Type of model to train')
    parser.add_argument('--target', type=str, default='magnitude',
                        help='Target variable to predict')
    parser.add_argument('--tune', action='store_true',
                        help='Perform hyperparameter tuning')

    args = parser.parse_args()

    main(
        data_path=args.data_path,
        model_type=args.model_type,
        target_column=args.target,
        tune_hyperparams=args.tune
    )