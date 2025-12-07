#!/usr/bin/env python
import os
import sys
import argparse
import pandas as pd
import numpy as np
from datetime import datetime

# Add project root to the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import modules from the project
from src.data_preprocessing import preprocess_data
from models.train import main as train_model
from src.earthquake_predictor import EarthquakePredictor, predict_from_csv, predict_from_input
from src.evaluate import evaluate_model


def ensure_directories():
    """Ensure all required directories exist"""
    directories = [
        'data/raw',
        'data/processed',
        'models/saved_model',
        'results'
    ]
    for directory in directories:
        os.makedirs(directory, exist_ok=True)


def run_preprocessing(args):
    """Run data preprocessing step"""
    print("\n=== PREPROCESSING DATA ===")
    processed_df = preprocess_data(args.input_dir, args.output_dir, args.filename)
    print(f"Preprocessing complete. Data shape: {processed_df.shape}")
    return processed_df


def run_training(args):
    """Run model training step"""
    print("\n=== TRAINING MODEL ===")
    data_path = os.path.join(args.output_dir, "processed_earthquake_data.csv")

    if not os.path.exists(data_path):
        print(f"Error: Processed data not found at {data_path}")
        print("Please run preprocessing first.")
        return None

    # Use the train module's main function
    train_model(
        data_path=data_path,
        model_type=args.model_type,
        target_column=args.target,
        tune_hyperparams=args.tune
    )

    return os.path.join('models', 'saved_model', f'{args.model_type}_model.pkl')


def run_evaluation(args, model_path):
    """Run model evaluation step"""
    print("\n=== EVALUATING MODEL ===")
    if not model_path or not os.path.exists(model_path):
        print("Error: No trained model found.")
        print("Please run training first.")
        return

    data_path = os.path.join(args.output_dir, "processed_earthquake_data.csv")
    results = evaluate_model(
        model_path=model_path,
        test_data_path=data_path,
        target_column=args.target
    )

    print(f"Evaluation Results:")
    print(f"RMSE: {results['rmse']:.4f}")
    print(f"MAE: {results['mae']:.4f}")
    print(f"R²: {results['r2']:.4f}")


def run_prediction(args, model_path):
    """Run prediction step"""
    print("\n=== MAKING PREDICTIONS ===")

    if args.predict_file:
        # Batch prediction from file
        if not os.path.exists(args.predict_file):
            print(f"Error: Prediction file not found: {args.predict_file}")
            return

        print(f"Making batch predictions from {args.predict_file}")
        output_path = predict_from_csv(args.predict_file, model_path, args.output_file)
        print(f"Predictions saved to {output_path}")

    elif all(x is not None for x in [args.latitude, args.longitude, args.depth]):
        # Single prediction from command line arguments
        print("Making single prediction from provided parameters")
        prediction = predict_from_input(args.latitude, args.longitude, args.depth)
        print(f"Predicted earthquake magnitude: {prediction:.2f}")

        # Save single prediction to results directory
        if args.output_file:
            output_path = args.output_file
        else:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_path = f'results/single_prediction_{timestamp}.csv'

        result_df = pd.DataFrame({
            'latitude': [args.latitude],
            'longitude': [args.longitude],
            'depth': [args.depth],
            'predicted_magnitude': [prediction],
            'prediction_time': [datetime.now().strftime('%Y-%m-%d %H:%M:%S')]
        })

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        result_df.to_csv(output_path, index=False)
        print(f"Prediction saved to {output_path}")

    else:
        # Interactive mode
        print("Enter earthquake information:")
        latitude = float(input("Latitude: "))
        longitude = float(input("Longitude: "))
        depth = float(input("Depth (km): "))

        prediction = predict_from_input(latitude, longitude, depth)
        print(f"Predicted earthquake magnitude: {prediction:.2f}")


def main():
    """Main function to run the earthquake prediction pipeline"""
    parser = argparse.ArgumentParser(description="Earthquake Prediction AI")

    # General arguments
    parser.add_argument('--input-dir', type=str, default='data/raw',
                        help='Directory containing raw data files')
    parser.add_argument('--output-dir', type=str, default='data/processed',
                        help='Directory to save processed data')
    parser.add_argument('--filename', type=str, default=None,
                        help='Specific filename to process (optional)')

    # Pipeline control arguments
    parser.add_argument('--preprocess-only', action='store_true',
                        help='Only run preprocessing step')
    parser.add_argument('--train-only', action='store_true',
                        help='Only run training step')
    parser.add_argument('--evaluate-only', action='store_true',
                        help='Only run evaluation step')
    parser.add_argument('--predict-only', action='store_true',
                        help='Only run prediction step')

    # Training arguments
    parser.add_argument('--model-type', type=str, default='random_forest',
                        choices=['random_forest', 'gradient_boosting', 'xgboost', 'ridge'],
                        help='Type of model to train')
    parser.add_argument('--target', type=str, default='magnitude',
                        help='Target variable to predict')
    parser.add_argument('--tune', action='store_true',
                        help='Perform hyperparameter tuning')

    # Prediction arguments
    parser.add_argument('--predict-file', type=str, default=None,
                        help='Path to CSV file with input data for prediction')
    parser.add_argument('--output-file', type=str, default=None,
                        help='Path to save predictions')
    parser.add_argument('--latitude', type=float, default=None,
                        help='Latitude for single prediction')
    parser.add_argument('--longitude', type=float, default=None,
                        help='Longitude for single prediction')
    parser.add_argument('--depth', type=float, default=None,
                        help='Depth for single prediction')

    args = parser.parse_args()

    # Ensure all directories exist
    ensure_directories()

    # Determine which steps to run
    run_all = not any([
        args.preprocess_only,
        args.train_only,
        args.evaluate_only,
        args.predict_only
    ])

    # Default model path
    model_path = os.path.join('models', 'saved_model', f'{args.model_type}_model.pkl')

    # Run the pipeline steps as requested
    if args.preprocess_only or run_all:
        run_preprocessing(args)

    if args.train_only or run_all:
        model_path = run_training(args)

    if args.evaluate_only or run_all:
        run_evaluation(args, model_path)

    if args.predict_only or run_all:
        run_prediction(args, model_path)

    print("\n=== PIPELINE COMPLETED ===")


if __name__ == "__main__":
    main()