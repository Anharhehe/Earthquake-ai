#!/usr/bin/env python
import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
import json
from datetime import datetime

# Add project root to the path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils import load_model, load_dataset, prepare_input_data, log_metrics


def evaluate_model(model_path, test_data_path=None, test_size=0.2, target_column='magnitude', random_state=42):
    """
    Evaluate a trained earthquake prediction model.

    Parameters:
    -----------
    model_path : str
        Path to the trained model file.
    test_data_path : str, optional
        Path to test data. If None, will split the training data.
    test_size : float, default=0.2
        Proportion of data to use for testing if test_data_path is None.
    target_column : str, default='magnitude'
        Name of the target column to predict.
    random_state : int, default=42
        Random state for reproducibility.

    Returns:
    --------
    dict
        Dictionary containing evaluation metrics.
    """
    # Load the model
    model = load_model(model_path)

    # Determine model type from path
    model_type = os.path.basename(model_path).split('_')[0]

    # Load metadata if available
    metadata_path = os.path.splitext(model_path)[0] + "_metadata.joblib"
    if os.path.exists(metadata_path):
        metadata = joblib.load(metadata_path)
        feature_list = metadata.get('features', {}).get('numeric', []) + metadata.get('features', {}).get('categorical',
                                                                                                          [])
    else:
        feature_list = None

    # Load scaler if available
    scaler_path = os.path.join(os.path.dirname(model_path), 'scaler.pkl')
    if os.path.exists(scaler_path):
        scaler = joblib.load(scaler_path)
    else:
        scaler = None

    # Load test data
    if test_data_path and os.path.exists(test_data_path):
        df = load_dataset(test_data_path)

        # Split into features and target
        if target_column in df.columns:
            X = df.drop(columns=[target_column])
            y = df[target_column]
        else:
            raise ValueError(f"Target column '{target_column}' not found in the dataset")

        # If we want to use a separate test set
        if test_size < 1.0:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state
            )
        else:
            # Use the entire dataset as test set
            X_test, y_test = X, y
    else:
        # No test data provided, check if we can find processed data
        processed_data_path = os.path.join('data', 'processed', 'processed_earthquake_data.csv')
        if os.path.exists(processed_data_path):
            df = load_dataset(processed_data_path)

            # Split into features and target
            if target_column in df.columns:
                X = df.drop(columns=[target_column])
                y = df[target_column]
            else:
                raise ValueError(f"Target column '{target_column}' not found in the dataset")

            # Split the data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state
            )
        else:
            raise FileNotFoundError(
                "No test data found. Please provide a test data path or ensure processed data exists.")

    # Prepare the input data
    X_test_prepared = prepare_input_data(X_test, feature_list, scaler)

    # Make predictions
    y_pred = model.predict(X_test_prepared)

    # Calculate evaluation metrics
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # Create results dictionary
    results = {
        'model_type': model_type,
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'test_samples': len(y_test),
        'evaluation_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }

    # Generate plots
    create_evaluation_plots(y_test, y_pred, model_type)

    # Save metrics to file
    results_dir = 'results'
    os.makedirs(results_dir, exist_ok=True)

    metrics_path = os.path.join(results_dir, f'{model_type}_evaluation_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(results, f, indent=4)

    # Also save as text file
    log_file = os.path.join(results_dir, f'{model_type}_evaluation_metrics.txt')
    log_metrics(results, model_type, log_file)

    print(f"Evaluation complete. Results saved to {metrics_path}")

    return results


def create_evaluation_plots(y_true, y_pred, model_type):
    """
    Create and save evaluation plots.

    Parameters:
    -----------
    y_true : array-like
        True target values.
    y_pred : array-like
        Predicted target values.
    model_type : str
        Type of model used.
    """
    # Create directory for plots
    results_dir = 'results'
    os.makedirs(results_dir, exist_ok=True)

    # Actual vs Predicted plot
    plt.figure(figsize=(10, 6))
    plt.scatter(y_true, y_pred, alpha=0.5)
    plt.plot([min(y_true), max(y_true)], [min(y_true), max(y_true)], 'r--')
    plt.xlabel('Actual Magnitude')
    plt.ylabel('Predicted Magnitude')
    plt.title(f'Actual vs Predicted - {model_type.replace("_", " ").title()}')
    plt.grid(True, alpha=0.3)

    # Save the plot
    plt.savefig(os.path.join(results_dir, f'{model_type}_actual_vs_predicted.png'))
    plt.close()

    # Residuals plot
    residuals = y_true - y_pred

    plt.figure(figsize=(10, 6))
    plt.scatter(y_pred, residuals, alpha=0.5)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel('Predicted Magnitude')
    plt.ylabel('Residuals')
    plt.title(f'Residuals Plot - {model_type.replace("_", " ").title()}')
    plt.grid(True, alpha=0.3)

    # Save the plot
    plt.savefig(os.path.join(results_dir, f'{model_type}_residuals.png'))
    plt.close()

    # Residuals distribution
    plt.figure(figsize=(10, 6))
    sns.histplot(residuals, kde=True)
    plt.xlabel('Residuals')
    plt.ylabel('Frequency')
    plt.title(f'Residuals Distribution - {model_type.replace("_", " ").title()}')
    plt.grid(True, alpha=0.3)

    # Save the plot
    plt.savefig(os.path.join(results_dir, f'{model_type}_residuals_distribution.png'))
    plt.close()


def cross_validate_model(model_path, data_path, target_column='magnitude', n_splits=5, random_state=42):
    """
    Perform cross-validation evaluation of the model.

    Parameters:
    -----------
    model_path : str
        Path to the trained model file.
    data_path : str
        Path to the dataset.
    target_column : str, default='magnitude'
        Name of the target column to predict.
    n_splits : int, default=5
        Number of cross-validation splits.
    random_state : int, default=42
        Random state for reproducibility.

    Returns:
    --------
    dict
        Dictionary containing cross-validation results.
    """
    from sklearn.model_selection import KFold, cross_val_score, cross_val_predict

    # Load the model
    model = load_model(model_path)

    # Load the data
    df = load_dataset(data_path)

    # Split into features and target
    if target_column in df.columns:
        X = df.drop(columns=[target_column])
        y = df[target_column]
    else:
        raise ValueError(f"Target column '{target_column}' not found in the dataset")

    # Set up K-Fold
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    # Perform cross-validation
    rmse_scores = np.sqrt(-cross_val_score(model, X, y, cv=kf, scoring='neg_mean_squared_error'))
    mae_scores = -cross_val_score(model, X, y, cv=kf, scoring='neg_mean_absolute_error')
    r2_scores = cross_val_score(model, X, y, cv=kf, scoring='r2')

    # Get cross-validation predictions
    y_pred = cross_val_predict(model, X, y, cv=kf)

    # Calculate overall metrics
    overall_rmse = np.sqrt(mean_squared_error(y, y_pred))
    overall_mae = mean_absolute_error(y, y_pred)
    overall_r2 = r2_score(y, y_pred)

    # Create results dictionary
    results = {
        'model_type': os.path.basename(model_path).split('_')[0],
        'cv_rmse_mean': rmse_scores.mean(),
        'cv_rmse_std': rmse_scores.std(),
        'cv_mae_mean': mae_scores.mean(),
        'cv_mae_std': mae_scores.std(),
        'cv_r2_mean': r2_scores.mean(),
        'cv_r2_std': r2_scores.std(),
        'overall_rmse': overall_rmse,
        'overall_mae': overall_mae,
        'overall_r2': overall_r2,
        'n_splits': n_splits,
        'evaluation_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }

    # Save results
    results_dir = 'results'
    os.makedirs(results_dir, exist_ok=True)

    model_type = results['model_type']
    metrics_path = os.path.join(results_dir, f'{model_type}_cv_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(results, f, indent=4)

    print(f"Cross-validation complete. Results saved to {metrics_path}")

    # Create actual vs predicted plot
    plt.figure(figsize=(10, 6))
    plt.scatter(y, y_pred, alpha=0.5)
    plt.plot([min(y), max(y)], [min(y), max(y)], 'r--')
    plt.xlabel('Actual Magnitude')
    plt.ylabel('Predicted Magnitude')
    plt.title(f'CV: Actual vs Predicted - {model_type.replace("_", " ").title()}')
    plt.grid(True, alpha=0.3)

    # Save the plot
    plt.savefig(os.path.join(results_dir, f'{model_type}_cv_actual_vs_predicted.png'))
    plt.close()

    return results


def evaluate_feature_importance(model_path, data_path, target_column='magnitude'):
    """
    Evaluate feature importance of the model.

    Parameters:
    -----------
    model_path : str
        Path to the trained model file.
    data_path : str
        Path to the dataset.
    target_column : str, default='magnitude'
        Name of the target column to predict.

    Returns:
    --------
    pandas.DataFrame
        DataFrame containing feature importance values.
    """
    # Load the model
    model = load_model(model_path)

    # Check if model has feature_importances_ attribute
    if not hasattr(model[-1], 'feature_importances_'):
        print("Model doesn't have feature importances attribute. Skipping feature importance evaluation.")
        return None

    # Load metadata for feature names
    metadata_path = os.path.splitext(model_path)[0] + "_metadata.joblib"
    if os.path.exists(metadata_path):
        metadata = joblib.load(metadata_path)
        feature_list = metadata.get('features', {}).get('numeric', []) + metadata.get('features', {}).get('categorical',
                                                                                                          [])
    else:
        # Try to extract feature names from the model
        if hasattr(model[0], 'get_feature_names_out'):
            try:
                feature_list = model[0].get_feature_names_out()
            except:
                feature_list = None
        else:
            feature_list = None

    # If still no feature names, load data and get column names
    if not feature_list:
        df = load_dataset(data_path)
        if target_column in df.columns:
            feature_list = df.drop(columns=[target_column]).columns.tolist()
        else:
            feature_list = df.columns.tolist()

    # Get feature importances
    importances = model[-1].feature_importances_

    # Match feature names with importances
    if len(feature_list) == len(importances):
        feature_importance = pd.DataFrame({
            'feature': feature_list,
            'importance': importances
        }).sort_values('importance', ascending=False)
    else:
        # Use indices if feature names don't match
        feature_importance = pd.DataFrame({
            'feature': [f'feature_{i}' for i in range(len(importances))],
            'importance': importances
        }).sort_values('importance', ascending=False)

    # Save to CSV
    results_dir = 'results'
    os.makedirs(results_dir, exist_ok=True)

    model_type = os.path.basename(model_path).split('_')[0]
    feature_imp_path = os.path.join(results_dir, f'{model_type}_feature_importance.csv')
    feature_importance.to_csv(feature_imp_path, index=False)

    # Plot feature importance
    plt.figure(figsize=(12, 8))
    top_features = feature_importance.head(20)  # Show top 20 features
    sns.barplot(x='importance', y='feature', data=top_features)
    plt.title(f'Top 20 Feature Importances - {model_type.replace("_", " ").title()}')
    plt.tight_layout()

    # Save the plot
    plt.savefig(os.path.join(results_dir, f'{model_type}_feature_importance.png'))
    plt.close()

    print(f"Feature importance saved to {feature_imp_path}")

    return feature_importance


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate earthquake prediction model")
    parser.add_argument('--model', type=str, default='models/saved_model/random_forest_model.pkl',
                        help='Path to the trained model')
    parser.add_argument('--data', type=str, default='data/processed/processed_earthquake_data.csv',
                        help='Path to the dataset for evaluation')
    parser.add_argument('--target', type=str, default='magnitude',
                        help='Target variable to predict')
    parser.add_argument('--test-size', type=float, default=0.2,
                        help='Proportion of data to use for testing')
    parser.add_argument('--cross-validate', action='store_true',
                        help='Perform cross-validation')
    parser.add_argument('--feature-importance', action='store_true',
                        help='Evaluate feature importance')

    args = parser.parse_args()

    if args.cross_validate:
        cross_validate_model(args.model, args.data, args.target)

    if args.feature_importance:
        evaluate_feature_importance(args.model, args.data, args.target)

    # Always run standard evaluation
    evaluate_model(args.model, args.data, args.test_size, args.target)