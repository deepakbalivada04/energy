#!/usr/bin/env python3
"""
Energy Consumption Optimization Project
=====================================

This project uses machine learning to predict and optimize energy usage in buildings
or industry. It analyzes historical energy consumption data to forecast future
consumption and provide actionable insights for improving efficiency.

Author: AI Assistant
Date: 2024
"""

import os
import sys
import warnings
import requests
import zipfile
import io
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Configuration
DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
TEST_SIZE = 0.2
FEATURE_COLUMNS = [
    'temperature', 'humidity', 'pressure', 'wind_speed', 
    'hour', 'day_of_week', 'month', 'is_weekend'
]

class EnergyConsumptionOptimizer:
    """
    Main class for energy consumption optimization using machine learning.
    """
    
    def __init__(self):
        """Initialize the optimizer and create necessary directories."""
        self.data = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.models = {}
        self.results = {}
        
        # Create directories
        DATA_DIR.mkdir(exist_ok=True)
        RESULTS_DIR.mkdir(exist_ok=True)
        
        # Set plotting style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
        
    def download_dataset(self):
        """
        Download energy consumption dataset from UCI Machine Learning Repository.
        Falls back to generating synthetic data if download fails.
        """
        print("🔍 Attempting to download energy consumption dataset...")
        
        # Try to download from UCI ML Repository
        dataset_urls = [
            "https://archive.ics.uci.edu/ml/machine-learning-databases/00235/UCI%20HAR%20Dataset.zip",
            "https://archive.ics.uci.edu/ml/machine-learning-databases/00374/energydata_complete.zip"
        ]
        
        for url in dataset_urls:
            try:
                print(f"📥 Trying to download from: {url}")
                response = requests.get(url, timeout=30)
                response.raise_for_status()
                
                # Extract and process the data
                with zipfile.ZipFile(io.BytesIO(response.content)) as zip_file:
                    zip_file.extractall(DATA_DIR)
                
                print("✅ Dataset downloaded successfully!")
                return self._load_downloaded_data()
                
            except Exception as e:
                print(f"❌ Download failed: {e}")
                continue
        
        # If all downloads fail, generate synthetic data
        print("⚠️  Download failed. Generating synthetic energy consumption data...")
        return self._generate_synthetic_data()
    
    def _load_downloaded_data(self):
        """Load and preprocess downloaded dataset."""
        # Look for CSV files in the data directory
        csv_files = list(DATA_DIR.glob("**/*.csv"))
        
        if csv_files:
            # Try to load the first CSV file
            try:
                self.data = pd.read_csv(csv_files[0])
                print(f"📊 Loaded dataset with {len(self.data)} rows and {len(self.data.columns)} columns")
                return self.data
            except Exception as e:
                print(f"❌ Error loading CSV: {e}")
        
        # If no suitable data found, generate synthetic data
        print("⚠️  No suitable data found. Generating synthetic data...")
        return self._generate_synthetic_data()
    
    def _generate_synthetic_data(self):
        """
        Generate synthetic energy consumption data for demonstration purposes.
        This creates realistic energy consumption patterns based on time and weather.
        """
        print("🔧 Generating synthetic energy consumption dataset...")
        
        # Generate date range for the last 2 years
        end_date = datetime.now()
        start_date = end_date - timedelta(days=730)
        date_range = pd.date_range(start=start_date, end=end_date, freq='H')
        
        # Create synthetic data
        n_samples = len(date_range)
        
        # Base energy consumption (kWh)
        base_consumption = 50
        
        # Generate features
        data = {
            'timestamp': date_range,
            'temperature': np.random.normal(20, 10, n_samples),  # Celsius
            'humidity': np.random.uniform(30, 80, n_samples),    # Percentage
            'pressure': np.random.normal(1013, 20, n_samples),   # hPa
            'wind_speed': np.random.exponential(5, n_samples),   # m/s
        }
        
        # Create DataFrame
        df = pd.DataFrame(data)
        
        # Add time-based features
        df['hour'] = df['timestamp'].dt.hour
        df['day_of_week'] = df['timestamp'].dt.dayofweek
        df['month'] = df['timestamp'].dt.month
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        
        # Generate realistic energy consumption based on features
        energy_consumption = (
            base_consumption +
            # Temperature effect (higher consumption in extreme temperatures)
            np.where(df['temperature'] < 10, 20, 0) +
            np.where(df['temperature'] > 30, 25, 0) +
            # Time of day effect (higher during business hours)
            np.where((df['hour'] >= 8) & (df['hour'] <= 18), 15, 0) +
            # Weekend effect (lower consumption on weekends)
            np.where(df['is_weekend'] == 1, -10, 0) +
            # Seasonal effect (higher in winter and summer)
            np.where(df['month'].isin([12, 1, 2, 6, 7, 8]), 10, 0) +
            # Random variation (reduced for better stability)
            np.random.normal(0, 3, n_samples)
        )
        
        # Ensure positive values
        energy_consumption = np.maximum(energy_consumption, 10)
        
        df['energy_consumption'] = energy_consumption
        
        # Add some missing values to simulate real-world data
        missing_mask = np.random.random(n_samples) < 0.05
        df.loc[missing_mask, 'temperature'] = np.nan
        df.loc[missing_mask, 'humidity'] = np.nan
        
        self.data = df
        print(f"✅ Generated synthetic dataset with {len(df)} rows")
        print(f"📊 Features: {list(df.columns)}")
        
        return df
    
    def preprocess_data(self):
        """
        Preprocess the data: handle missing values, convert timestamps, engineer features.
        """
        print("\n🔧 Preprocessing data...")
        
        if self.data is None:
            raise ValueError("No data loaded. Please download or generate data first.")
        
        # Create a copy for preprocessing
        df = self.data.copy()
        
        # Handle missing values
        print("   - Handling missing values...")
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        imputer = SimpleImputer(strategy='mean')
        df[numeric_columns] = imputer.fit_transform(df[numeric_columns])
        
        # Ensure timestamp is datetime
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Feature engineering
        print("   - Engineering features...")
        if 'timestamp' in df.columns:
            df['hour'] = df['timestamp'].dt.hour
            df['day_of_week'] = df['timestamp'].dt.dayofweek
            df['month'] = df['timestamp'].dt.month
            df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
            df['season'] = df['month'].map({12: 'winter', 1: 'winter', 2: 'winter',
                                           3: 'spring', 4: 'spring', 5: 'spring',
                                           6: 'summer', 7: 'summer', 8: 'summer',
                                           9: 'fall', 10: 'fall', 11: 'fall'})
        
        # Create cyclical features for time
        if 'hour' in df.columns:
            df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
            df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        
        if 'day_of_week' in df.columns:
            df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
            df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        
        # Add interaction features
        if all(col in df.columns for col in ['temperature', 'humidity']):
            df['temp_humidity_interaction'] = df['temperature'] * df['humidity']
        
        # Select features and target
        feature_cols = [col for col in FEATURE_COLUMNS if col in df.columns]
        target_col = 'energy_consumption'
        
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in data")
        
        # Remove rows with missing target values
        df = df.dropna(subset=[target_col])
        
        # Prepare features and target
        X = df[feature_cols].copy()
        y = df[target_col].copy()
        
        # Scale features
        print("   - Scaling features...")
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=feature_cols, index=X.index)
        
        # Split data
        print("   - Splitting data into train/test sets...")
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X_scaled, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )
        
        print(f"✅ Preprocessing complete!")
        print(f"   - Training set: {len(self.X_train)} samples")
        print(f"   - Test set: {len(self.X_test)} samples")
        print(f"   - Features: {feature_cols}")
        
        return X_scaled, y
    
    def perform_exploratory_analysis(self):
        """
        Perform exploratory data analysis and create visualizations.
        """
        print("\n📊 Performing exploratory data analysis...")
        
        if self.data is None:
            raise ValueError("No data loaded. Please download or generate data first.")
        
        # Create subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Energy Consumption Data Analysis', fontsize=16, fontweight='bold')
        
        # 1. Energy consumption over time
        if 'timestamp' in self.data.columns:
            sample_data = self.data.sample(min(1000, len(self.data)), random_state=RANDOM_STATE)
            axes[0, 0].scatter(sample_data['timestamp'], sample_data['energy_consumption'], 
                              alpha=0.6, s=20)
            axes[0, 0].set_title('Energy Consumption Over Time')
            axes[0, 0].set_xlabel('Timestamp')
            axes[0, 0].set_ylabel('Energy Consumption (kWh)')
            axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 2. Energy consumption by hour
        if 'hour' in self.data.columns:
            hourly_consumption = self.data.groupby('hour')['energy_consumption'].mean()
            axes[0, 1].plot(hourly_consumption.index, hourly_consumption.values, 
                           marker='o', linewidth=2, markersize=6)
            axes[0, 1].set_title('Average Energy Consumption by Hour')
            axes[0, 1].set_xlabel('Hour of Day')
            axes[0, 1].set_ylabel('Average Energy Consumption (kWh)')
            axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Energy consumption by day of week
        if 'day_of_week' in self.data.columns:
            day_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
            daily_consumption = self.data.groupby('day_of_week')['energy_consumption'].mean()
            axes[0, 2].bar(daily_consumption.index, daily_consumption.values, 
                          color='skyblue', alpha=0.7)
            axes[0, 2].set_title('Average Energy Consumption by Day of Week')
            axes[0, 2].set_xlabel('Day of Week')
            axes[0, 2].set_ylabel('Average Energy Consumption (kWh)')
            axes[0, 2].set_xticks(range(7))
            axes[0, 2].set_xticklabels(day_names, rotation=45)
        
        # 4. Temperature vs Energy Consumption
        if 'temperature' in self.data.columns:
            sample_data = self.data.sample(min(1000, len(self.data)), random_state=RANDOM_STATE)
            axes[1, 0].scatter(sample_data['temperature'], sample_data['energy_consumption'], 
                              alpha=0.6, s=20)
            axes[1, 0].set_title('Temperature vs Energy Consumption')
            axes[1, 0].set_xlabel('Temperature (°C)')
            axes[1, 0].set_ylabel('Energy Consumption (kWh)')
            
            # Add trend line (with error handling)
            try:
                # Filter out any infinite or NaN values
                valid_mask = np.isfinite(sample_data['temperature']) & np.isfinite(sample_data['energy_consumption'])
                if valid_mask.sum() > 10:  # Need at least 10 valid points
                    temp_valid = sample_data.loc[valid_mask, 'temperature']
                    energy_valid = sample_data.loc[valid_mask, 'energy_consumption']
                    
                    # Use more robust polynomial fitting
                    z = np.polyfit(temp_valid, energy_valid, 1)
                    p = np.poly1d(z)
                    axes[1, 0].plot(temp_valid, p(temp_valid), "r--", alpha=0.8, label='Trend Line')
                    axes[1, 0].legend()
            except Exception as e:
                print(f"   ⚠️  Could not add trend line: {e}")
                # Continue without trend line
        
        # 5. Energy consumption distribution
        axes[1, 1].hist(self.data['energy_consumption'], bins=50, alpha=0.7, 
                        color='lightgreen', edgecolor='black')
        axes[1, 1].set_title('Energy Consumption Distribution')
        axes[1, 1].set_xlabel('Energy Consumption (kWh)')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].grid(True, alpha=0.3)
        
        # 6. Correlation heatmap
        try:
            numeric_cols = self.data.select_dtypes(include=[np.number]).columns
            # Filter out columns with all NaN values
            numeric_cols = [col for col in numeric_cols if not self.data[col].isna().all()]
            
            if len(numeric_cols) > 1:
                correlation_matrix = self.data[numeric_cols].corr()
                # Handle any remaining NaN values in correlation matrix
                correlation_matrix = correlation_matrix.fillna(0)
                sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                           ax=axes[1, 2], fmt='.2f', square=True)
                axes[1, 2].set_title('Feature Correlation Matrix')
            else:
                axes[1, 2].text(0.5, 0.5, 'Insufficient numeric data\nfor correlation matrix', 
                               ha='center', va='center', transform=axes[1, 2].transAxes)
                axes[1, 2].set_title('Feature Correlation Matrix')
        except Exception as e:
            print(f"   ⚠️  Could not create correlation matrix: {e}")
            axes[1, 2].text(0.5, 0.5, 'Error creating\ncorrelation matrix', 
                           ha='center', va='center', transform=axes[1, 2].transAxes)
            axes[1, 2].set_title('Feature Correlation Matrix')
        
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / 'exploratory_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Exploratory analysis complete! Check 'results/exploratory_analysis.png'")
        
        # Print summary statistics
        print("\n📈 Data Summary Statistics:")
        print(self.data.describe())
        
        return fig
    
    def train_models(self):
        """
        Train Linear Regression and Random Forest models.
        """
        print("\n🤖 Training machine learning models...")
        
        if self.X_train is None or self.y_train is None:
            raise ValueError("Data not prepared. Please run preprocess_data() first.")
        
        # Train Linear Regression
        print("   - Training Linear Regression...")
        lr_model = LinearRegression()
        lr_model.fit(self.X_train, self.y_train)
        self.models['Linear Regression'] = lr_model
        
        # Train Random Forest
        print("   - Training Random Forest Regressor...")
        rf_model = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
        rf_model.fit(self.X_train, self.y_train)
        self.models['Random Forest'] = rf_model
        
        print("✅ Model training complete!")
        return self.models
    
    def perform_hyperparameter_tuning(self):
        """
        Perform hyperparameter tuning for Random Forest using GridSearchCV.
        """
        print("\n🔍 Performing hyperparameter tuning for Random Forest...")
        
        if self.X_train is None or self.y_train is None:
            raise ValueError("Data not prepared. Please run preprocess_data() first.")
        
        # Define parameter grid
        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [5, 10, 15, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }
        
        # Perform grid search
        rf = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1)
        grid_search = GridSearchCV(
            rf, param_grid, cv=5, scoring='neg_mean_squared_error', 
            n_jobs=-1, verbose=1
        )
        
        grid_search.fit(self.X_train, self.y_train)
        
        # Get best model
        best_rf = grid_search.best_estimator_
        self.models['Random Forest (Tuned)'] = best_rf
        
        print(f"✅ Hyperparameter tuning complete!")
        print(f"   - Best parameters: {grid_search.best_params_}")
        print(f"   - Best CV score: {-grid_search.best_score_:.4f}")
        
        return best_rf
    
    def evaluate_models(self):
        """
        Evaluate all trained models and compare their performance.
        """
        print("\n📊 Evaluating model performance...")
        
        if not self.models:
            raise ValueError("No models trained. Please run train_models() first.")
        
        results = {}
        
        for name, model in self.models.items():
            print(f"   - Evaluating {name}...")
            
            # Make predictions
            y_pred = model.predict(self.X_test)
            
            # Calculate metrics
            mae = mean_absolute_error(self.y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(self.y_test, y_pred))
            r2 = r2_score(self.y_test, y_pred)
            
            results[name] = {
                'MAE': mae,
                'RMSE': rmse,
                'R²': r2,
                'predictions': y_pred
            }
            
            print(f"     MAE: {mae:.4f}")
            print(f"     RMSE: {rmse:.4f}")
            print(f"     R²: {r2:.4f}")
        
        self.results = results
        print("✅ Model evaluation complete!")
        return results
    
    def create_evaluation_plots(self):
        """
        Create plots comparing model predictions vs actual values.
        """
        print("\n📈 Creating evaluation plots...")
        
        if not self.results:
            raise ValueError("No results available. Please run evaluate_models() first.")
        
        n_models = len(self.results)
        fig, axes = plt.subplots(2, n_models, figsize=(6*n_models, 12))
        
        if n_models == 1:
            axes = axes.reshape(2, 1)
        
        for i, (name, result) in enumerate(self.results.items()):
            y_pred = result['predictions']
            
            # Predictions vs Actual
            axes[0, i].scatter(self.y_test, y_pred, alpha=0.6, s=30)
            axes[0, i].plot([self.y_test.min(), self.y_test.max()], 
                           [self.y_test.min(), self.y_test.max()], 'r--', lw=2)
            axes[0, i].set_xlabel('Actual Energy Consumption (kWh)')
            axes[0, i].set_ylabel('Predicted Energy Consumption (kWh)')
            axes[0, i].set_title(f'{name}\nPredictions vs Actual')
            axes[0, i].grid(True, alpha=0.3)
            
            # Residuals plot
            residuals = self.y_test - y_pred
            axes[1, i].scatter(y_pred, residuals, alpha=0.6, s=30)
            axes[1, i].axhline(y=0, color='r', linestyle='--', lw=2)
            axes[1, i].set_xlabel('Predicted Energy Consumption (kWh)')
            axes[1, i].set_ylabel('Residuals (Actual - Predicted)')
            axes[1, i].set_title(f'{name}\nResiduals Plot')
            axes[1, i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / 'model_evaluation.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Evaluation plots created! Check 'results/model_evaluation.png'")
        return fig
    
    def analyze_feature_importance(self):
        """
        Analyze and visualize feature importance for Random Forest models.
        """
        print("\n🔍 Analyzing feature importance...")
        
        rf_models = {name: model for name, model in self.models.items() 
                    if 'Random Forest' in name}
        
        if not rf_models:
            print("⚠️  No Random Forest models found for feature importance analysis.")
            return None
        
        fig, axes = plt.subplots(1, len(rf_models), figsize=(6*len(rf_models), 6))
        
        if len(rf_models) == 1:
            axes = [axes]
        
        for i, (name, model) in enumerate(rf_models.items()):
            # Get feature importance
            feature_importance = pd.DataFrame({
                'feature': self.X_train.columns,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=True)
            
            # Plot feature importance
            axes[i].barh(range(len(feature_importance)), feature_importance['importance'])
            axes[i].set_yticks(range(len(feature_importance)))
            axes[i].set_yticklabels(feature_importance['feature'])
            axes[i].set_xlabel('Feature Importance')
            axes[i].set_title(f'{name}\nFeature Importance')
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / 'feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Feature importance analysis complete! Check 'results/feature_importance.png'")
        return fig
    
    def generate_insights_report(self):
        """
        Generate a comprehensive insights report based on the analysis.
        """
        print("\n📋 Generating insights report...")
        
        if not self.results:
            raise ValueError("No results available. Please run evaluate_models() first.")
        
        # Find best model
        best_model = max(self.results.items(), key=lambda x: x[1]['R²'])
        best_name, best_metrics = best_model
        
        # Create insights report
        report = f"""
ENERGY CONSUMPTION OPTIMIZATION - INSIGHTS REPORT
{'='*60}

DATASET OVERVIEW:
- Total samples: {len(self.data):,}
- Training samples: {len(self.X_train):,}
- Testing samples: {len(self.X_test):,}
- Features used: {', '.join(self.X_train.columns)}

MODEL PERFORMANCE COMPARISON:
{'='*60}
"""
        
        for name, metrics in self.results.items():
            report += f"""
{name}:
- Mean Absolute Error (MAE): {metrics['MAE']:.4f} kWh
- Root Mean Squared Error (RMSE): {metrics['RMSE']:.4f} kWh
- R² Score: {metrics['R²']:.4f}
"""
        
        report += f"""
BEST PERFORMING MODEL: {best_name}
- R² Score: {best_metrics['R²']:.4f}
- This means the model explains {best_metrics['R²']*100:.1f}% of the variance in energy consumption

KEY INSIGHTS:
{'='*60}
1. Model Accuracy: The {best_name} model provides the best predictions with an R² score of {best_metrics['R²']:.4f}

2. Prediction Error: On average, predictions deviate by {best_metrics['MAE']:.2f} kWh from actual values

3. Feature Importance: For Random Forest models, check the feature importance plot to understand which factors most influence energy consumption

4. Optimization Opportunities: Use the trained model to predict energy consumption for different scenarios and identify optimization strategies

RECOMMENDATIONS:
{'='*60}
1. Monitor the identified key features (temperature, time patterns, etc.) for energy optimization
2. Use the model for predictive maintenance and energy planning
3. Consider implementing the insights in building management systems
4. Regularly retrain the model with new data for improved accuracy

Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
        
        # Save report
        report_path = RESULTS_DIR / 'insights_report.txt'
        with open(report_path, 'w') as f:
            f.write(report)
        
        print(report)
        print(f"✅ Insights report saved to 'results/insights_report.txt'")
        
        return report
    
    def run_complete_analysis(self):
        """
        Run the complete energy consumption optimization analysis pipeline.
        """
        print("🚀 Starting Energy Consumption Optimization Analysis...")
        print("="*60)
        
        try:
            # Step 1: Download/Generate data
            self.download_dataset()
            
            # Step 2: Preprocess data
            self.preprocess_data()
            
            # Step 3: Exploratory analysis
            self.perform_exploratory_analysis()
            
            # Step 4: Train models
            self.train_models()
            
            # Step 5: Optional hyperparameter tuning
            print("\n❓ Would you like to perform hyperparameter tuning? (y/n): ", end="")
            user_input = input().lower().strip()
            if user_input in ['y', 'yes']:
                self.perform_hyperparameter_tuning()
            
            # Step 6: Evaluate models
            self.evaluate_models()
            
            # Step 7: Create evaluation plots
            self.create_evaluation_plots()
            
            # Step 8: Analyze feature importance
            self.analyze_feature_importance()
            
            # Step 9: Generate insights report
            self.generate_insights_report()
            
            print("\n🎉 Analysis complete! Check the 'results/' folder for all outputs.")
            print("="*60)
            
        except Exception as e:
            print(f"\n❌ Error during analysis: {e}")
            import traceback
            traceback.print_exc()
            return False
        
        return True


def main():
    """Main function to run the energy consumption optimization analysis."""
    print("🔋 Energy Consumption Optimization Project")
    print("="*50)
    
    # Create optimizer instance
    optimizer = EnergyConsumptionOptimizer()
    
    # Run complete analysis
    success = optimizer.run_complete_analysis()
    
    if success:
        print("\n✅ Project completed successfully!")
        print("📁 Check the 'results/' folder for all generated files:")
        print("   - exploratory_analysis.png")
        print("   - model_evaluation.png")
        print("   - feature_importance.png")
        print("   - insights_report.txt")
    else:
        print("\n❌ Project encountered errors. Please check the output above.")


if __name__ == "__main__":
    main()
