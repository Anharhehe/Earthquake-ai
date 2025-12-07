#!/usr/bin/env python
# earthquake_predictor.py - Main module for making earthquake predictions

import os
import pandas as pd
import numpy as np
import joblib
import sys
from datetime import datetime

# Add the project root to the path so we can import from utils
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils import load_model, prepare_input_data


class EarthquakePredictor:
    def __init__(self, model_path=None, scaler_path=None, features_path=None):
        """Initialize the earthquake predictor with a trained model"""
        # Default paths if not specified
        self.model_dir = 'models/saved_model'
        self.model_path = model_path or os.path.join(self.model_dir, 'random_forest_model.pkl')
        self.scaler_path = scaler_path or os.path.join(self.model_dir, 'scaler.pkl')
        self.features_path = features_path or os.path.join(self.model_dir, 'feature_list.pkl')

        # Load the model and associated data
        self.model = load_model(self.model_path)

        # Load the scaler if it exists
        if os.path.exists(self.scaler_path):
            self.scaler = joblib.load(self.scaler_path)
        else:
            self.scaler = None
            print("No scaler found. Raw features will be used.")

        # Load feature list if it exists
        if os.path.exists(self.features_path):
            self.features = joblib.load(self.features_path)
        else:
            self.features = None
            print("No feature list found. All input features will be used.")

    def predict_single(self, data):
        """Make a prediction for a single earthquake event"""
        # Convert data to DataFrame if it's a dict
        if isinstance(data, dict):
            data = pd.DataFrame([data])

        # Prepare the input data
        processed_data = prepare_input_data(data, self.features, self.scaler)

        # Make prediction
        prediction = self.model.predict(processed_data)[0]

        return prediction

    def predict_batch(self, data_path):
        """Make predictions for a batch of earthquake events from a CSV file"""
        # Load the data
        if isinstance(data_path, str):
            data = pd.read_csv(data_path)
        else:
            data = data_path  # Assume it's already a DataFrame

        # Prepare the input data
        processed_data = prepare_input_data(data, self.features, self.scaler)

        # Make predictions
        predictions = self.model.predict(processed_data)

        # Add predictions to the original data
        result = data.copy()
        result['predicted_magnitude'] = predictions

        return result

    def save_predictions(self, predictions, output_path=None):
        """Save the predictions to a CSV file"""
        if output_path is None:
            os.makedirs('results', exist_ok=True)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_path = f'results/predictions_{timestamp}.csv'

        predictions.to_csv(output_path, index=False)
        print(f"Predictions saved to {output_path}")

        return output_path


def predict_from_csv(input_path, model_path=None, output_path=None):
    """Function to make predictions from a CSV file"""
    # Initialize the predictor
    predictor = EarthquakePredictor(model_path)

    # Make predictions
    predictions = predictor.predict_batch(input_path)

    # Save predictions
    saved_path = predictor.save_predictions(predictions, output_path)

    return saved_path


def predict_from_input(latitude, longitude, depth, time=None, **kwargs):
    """Function to make a prediction from manual input"""
    # Create a dictionary with the input data
    data = {
        'latitude': latitude,
        'longitude': longitude,
        'depth': depth
    }

    # Add time information if provided
    if time:
        data['date_time'] = time
    else:
        now = datetime.now()
        data['year'] = now.year
        data['month'] = now.month
        data['day'] = now.day
        data['hour'] = now.hour

        # Add cyclical features
        data['month_sin'] = np.sin(2 * np.pi * data['month'] / 12)
        data['month_cos'] = np.cos(2 * np.pi * data['month'] / 12)
        data['day_sin'] = np.sin(2 * np.pi * data['day'] / 31)
        data['day_cos'] = np.cos(2 * np.pi * data['day'] / 31)
        data['hour_sin'] = np.sin(2 * np.pi * data['hour'] / 24)
        data['hour_cos'] = np.cos(2 * np.pi * data['hour'] / 24)

    # Add depth category
    if depth <= 70:
        data['depth_category'] = 'shallow'
    elif depth <= 300:
        data['depth_category'] = 'intermediate'
    else:
        data['depth_category'] = 'deep'

    # Add any additional features provided
    for key, value in kwargs.items():
        data[key] = value

    # Initialize the predictor
    predictor = EarthquakePredictor()

    # Make prediction
    prediction = predictor.predict_single(data)

    return prediction


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Make earthquake predictions")
    parser.add_argument('--input', type=str, default=None,
                        help='Path to CSV file with input data')
    parser.add_argument('--output', type=str, default=None,
                        help='Path to save predictions')
    parser.add_argument('--model', type=str, default=None,
                        help='Path to the trained model')
    parser.add_argument('--latitude', type=float, default=None,
                        help='Latitude for single prediction')
    parser.add_argument('--longitude', type=float, default=None,
                        help='Longitude for single prediction')
    parser.add_argument('--depth', type=float, default=None,
                        help='Depth for single prediction')

    args = parser.parse_args()

    if args.input:
        # Batch prediction from CSV
        predict_from_csv(args.input, args.model, args.output)
    elif all(x is not None for x in [args.latitude, args.longitude, args.depth]):
        # Single prediction from command line arguments
        prediction = predict_from_input(args.latitude, args.longitude, args.depth)
        print(f"Predicted earthquake magnitude: {prediction:.2f}")
    else:
        # Interactive mode
        print("Enter earthquake information:")
        latitude = float(input("Latitude: "))
        longitude = float(input("Longitude: "))
        depth = float(input("Depth (km): "))

        prediction = predict_from_input(latitude, longitude, depth)
        print(f"Predicted earthquake magnitude: {prediction:.2f}")