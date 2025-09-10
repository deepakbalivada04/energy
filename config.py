
"""
Configuration file for Energy Consumption Optimization Project
==========================================================

This file contains all configurable parameters for the project.
Modify these values to customize the analysis according to your needs.
"""

import numpy as np
from pathlib import Path

# Project paths
DATA_DIR = Path("data")
RESULTS_DIR = Path("results")

# Data configuration
TEST_SIZE = 0.2  # Proportion of data to use for testing
RANDOM_STATE = 42  # Random seed for reproducibility

# Feature configuration
FEATURE_COLUMNS = [
    'temperature',      # Temperature in Celsius
    'humidity',        # Humidity percentage
    'pressure',        # Atmospheric pressure in hPa
    'wind_speed',      # Wind speed in m/s
    'hour',           # Hour of day (0-23)
    'day_of_week',    # Day of week (0-6, Monday=0)
    'month',          # Month (1-12)
    'is_weekend'      # Binary indicator for weekends
]

# Synthetic data generation parameters
SYNTHETIC_DATA_CONFIG = {
    'base_consumption': 50,      # Base energy consumption in kWh
    'temperature_effect_cold': 20,    # Additional consumption below 10°C
    'temperature_effect_hot': 25,     # Additional consumption above 30°C
    'business_hours_effect': 15,      # Additional consumption during business hours
    'weekend_effect': -10,            # Reduction in consumption on weekends
    'seasonal_effect': 10,            # Additional consumption in extreme seasons
    'random_variation': 5,            # Standard deviation of random noise
    'missing_data_rate': 0.05,        # Proportion of missing values to simulate
    'data_duration_days': 730         # Number of days of data to generate
}

# Machine learning model parameters
MODEL_CONFIG = {
    'Linear Regression': {
        'model_type': 'linear_regression',
        'parameters': {}
    },
    'Random Forest': {
        'model_type': 'random_forest',
        'parameters': {
            'n_estimators': 100,
            'max_depth': 10,
            'random_state': RANDOM_STATE,
            'n_jobs': -1
        }
    }
}

# Hyperparameter tuning configuration
HYPERPARAMETER_TUNING_CONFIG = {
    'Random Forest': {
        'param_grid': {
            'n_estimators': [50, 100, 200],
            'max_depth': [5, 10, 15, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        },
        'cv_folds': 5,
        'scoring': 'neg_mean_squared_error',
        'n_jobs': -1
    }
}

# Visualization configuration
VISUALIZATION_CONFIG = {
    'figure_size': (18, 12),
    'dpi': 300,
    'color_palette': 'husl',
    'plot_style': 'seaborn-v0_8',
    'sample_size': 1000,  # Maximum samples for scatter plots
    'histogram_bins': 50
}

# Dataset download configuration
DATASET_CONFIG = {
    'download_timeout': 30,  # Timeout for dataset downloads in seconds
    'dataset_urls': [
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00235/UCI%20HAR%20Dataset.zip",
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00374/energydata_complete.zip"
    ]
}

# Evaluation metrics configuration
EVALUATION_CONFIG = {
    'metrics': ['MAE', 'RMSE', 'R²'],
    'plot_types': ['predictions_vs_actual', 'residuals', 'feature_importance']
}

# Feature engineering configuration
FEATURE_ENGINEERING_CONFIG = {
    'create_cyclical_features': True,      # Create sin/cos features for time
    'create_interaction_features': True,   # Create interaction terms
    'handle_missing_values': True,         # Impute missing values
    'scale_features': True,                # Standardize features
    'imputation_strategy': 'mean'          # Strategy for handling missing values
}

# Logging configuration
LOGGING_CONFIG = {
    'verbose': True,           # Print detailed progress information
    'save_logs': False,        # Save logs to file
    'log_level': 'INFO'        # Logging level
}
