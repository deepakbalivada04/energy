# Energy Consumption Optimization Project

This project uses machine learning to predict and optimize energy usage in buildings or industry. It analyzes historical energy consumption data to forecast future consumption and provide actionable insights for improving efficiency.

## Features

- **Dynamic Dataset Download**: Automatically downloads publicly available energy consumption datasets
- **Data Preprocessing**: Handles missing values, converts timestamps, and engineers features
- **Exploratory Data Analysis**: Visualizes usage patterns with interactive charts
- **Machine Learning Models**: Implements Linear Regression and Random Forest Regressor
- **Model Evaluation**: Comprehensive metrics including MAE, RMSE, and R² score
- **Hyperparameter Tuning**: Optional GridSearchCV for Random Forest optimization
- **Visualization**: Predictions vs actuals plots and usage pattern analysis

## Project Structure

```
energy/
├── requirements.txt          # Python dependencies
├── README.md               # Project documentation
├── energy_optimization.py  # Main project file
├── data/                   # Data storage directory
└── results/                # Output and visualization results
```

## Setup Instructions

1. **Install Python Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Project**:
   ```bash
   python energy_optimization.py
   ```

3. **View Results**: 
   - Check the `results/` folder for generated visualizations
   - Review console output for model performance metrics

## Dataset

The project automatically downloads energy consumption data from the UCI Machine Learning Repository. The dataset includes:
- Historical energy consumption readings
- Timestamp information
- Building characteristics
- Weather data (if available)

## Machine Learning Models

1. **Linear Regression**: Baseline model for energy consumption prediction
2. **Random Forest Regressor**: Advanced ensemble method with hyperparameter tuning

## Evaluation Metrics

- **Mean Absolute Error (MAE)**: Average absolute difference between predictions and actuals
- **Root Mean Squared Error (RMSE)**: Square root of average squared differences
- **R² Score**: Proportion of variance explained by the model (0-1, higher is better)

## Output

The project generates:
- Data preprocessing summary
- Exploratory data analysis plots
- Model performance comparison
- Prediction vs actual visualization
- Feature importance analysis (for Random Forest)

## Customization

- Modify `FEATURE_COLUMNS` to use different input features
- Adjust `TEST_SIZE` for different train/test splits
- Change `RANDOM_STATE` for reproducible results
- Modify hyperparameter grids in `perform_hyperparameter_tuning()`

## Requirements

- Python 3.8+
- Internet connection for dataset download
- Sufficient disk space for data storage
- Recommended: 8GB+ RAM for large datasets

## Troubleshooting

- If dataset download fails, check internet connection
- For memory issues, reduce dataset size or use data sampling
- Ensure all dependencies are properly installed
