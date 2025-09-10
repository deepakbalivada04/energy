# Energy Consumption Optimization Project - Structure

This document provides a detailed overview of the project structure and the purpose of each file.

## 📁 Project Directory Structure

```
energy/
├── 📄 requirements.txt              # Python dependencies
├── 📄 README.md                    # Project documentation and setup guide
├── 📄 energy_optimization.py       # Main project implementation
├── 📄 demo_run.py                  # Demo script (no user input required)
├── 📄 config.py                    # Configuration parameters
├── 📄 test_installation.py         # Installation verification script
├── 📄 run.bat                      # Windows batch file for easy execution
├── 📄 PROJECT_STRUCTURE.md         # This file - project structure documentation
├── 📁 data/                        # Data storage directory (created automatically)
└── 📁 results/                     # Output and visualization results (created automatically)
```

## 📋 File Descriptions

### Core Project Files

#### `energy_optimization.py` - Main Implementation
- **Purpose**: Contains the complete Energy Consumption Optimization system
- **Key Components**:
  - `EnergyConsumptionOptimizer` class with all ML functionality
  - Data download/generation capabilities
  - Data preprocessing and feature engineering
  - Machine learning model training (Linear Regression + Random Forest)
  - Hyperparameter tuning with GridSearchCV
  - Model evaluation and comparison
  - Visualization generation
  - Insights report generation
- **Usage**: Main entry point for the project

#### `demo_run.py` - Demo Script
- **Purpose**: Automated demo that runs the complete analysis without user input
- **Features**: 
  - Skips hyperparameter tuning for faster execution
  - Perfect for demonstrations and testing
  - Generates all visualizations and reports automatically
- **Usage**: `python demo_run.py`

#### `config.py` - Configuration
- **Purpose**: Centralized configuration for all project parameters
- **Configurable Items**:
  - Data paths and sizes
  - Feature columns
  - Model parameters
  - Visualization settings
  - Hyperparameter tuning grids
- **Usage**: Modify this file to customize the analysis

### Setup and Testing Files

#### `requirements.txt` - Dependencies
- **Purpose**: Lists all required Python packages with version constraints
- **Key Packages**:
  - pandas, numpy: Data manipulation
  - scikit-learn: Machine learning algorithms
  - matplotlib, seaborn: Visualization
  - requests: Dataset download
- **Usage**: `pip install -r requirements.txt`

#### `test_installation.py` - Installation Test
- **Purpose**: Verifies that all dependencies are properly installed
- **Tests**:
  - Package import verification
  - Project module import
  - Basic functionality testing
- **Usage**: `python test_installation.py`

#### `run.bat` - Windows Execution
- **Purpose**: Windows batch file for easy project execution
- **Features**:
  - Automatically installs dependencies
  - Runs the main project
  - Waits for user input before closing
- **Usage**: Double-click `run.bat` on Windows

### Documentation Files

#### `README.md` - Project Guide
- **Purpose**: Comprehensive project documentation
- **Contents**:
  - Project overview and features
  - Setup instructions
  - Usage guide
  - Troubleshooting tips
- **Usage**: Reference for users and developers

#### `PROJECT_STRUCTURE.md` - This File
- **Purpose**: Detailed explanation of project organization
- **Contents**:
  - File structure overview
  - Component descriptions
  - Usage instructions
- **Usage**: Understanding project architecture

### Generated Directories

#### `data/` - Data Storage
- **Purpose**: Stores downloaded datasets and generated data
- **Contents**:
  - Downloaded energy consumption datasets
  - Extracted CSV files
  - Generated synthetic data (if downloads fail)
- **Creation**: Automatically created when project runs

#### `results/` - Output Storage
- **Purpose**: Stores all generated visualizations and reports
- **Contents**:
  - `exploratory_analysis.png`: Data analysis plots
  - `model_evaluation.png`: Model performance comparisons
  - `feature_importance.png`: Feature importance analysis
  - `insights_report.txt`: Comprehensive analysis report
- **Creation**: Automatically created when project runs

## 🔧 Project Workflow

### 1. Setup Phase
```bash
# Install dependencies
pip install -r requirements.txt

# Test installation
python test_installation.py
```

### 2. Execution Phase
```bash
# Run with user interaction
python energy_optimization.py

# Run automated demo
python demo_run.py

# Windows users can use
run.bat
```

### 3. Analysis Pipeline
1. **Data Acquisition**: Download real datasets or generate synthetic data
2. **Data Preprocessing**: Handle missing values, engineer features, scale data
3. **Exploratory Analysis**: Visualize patterns and correlations
4. **Model Training**: Train Linear Regression and Random Forest models
5. **Hyperparameter Tuning**: Optimize Random Forest parameters (optional)
6. **Model Evaluation**: Compare performance using MAE, RMSE, and R²
7. **Visualization**: Create prediction plots and feature importance charts
8. **Insights Generation**: Generate comprehensive analysis report

## 🎯 Key Features

### Data Handling
- **Dynamic Download**: Attempts to download real energy datasets
- **Fallback Generation**: Creates realistic synthetic data if downloads fail
- **Missing Value Handling**: Imputes missing data using mean values
- **Feature Engineering**: Creates time-based and interaction features

### Machine Learning
- **Multiple Models**: Linear Regression + Random Forest comparison
- **Hyperparameter Tuning**: GridSearchCV for Random Forest optimization
- **Comprehensive Evaluation**: MAE, RMSE, R² metrics
- **Feature Importance**: Analysis of Random Forest feature contributions

### Visualization
- **Exploratory Analysis**: 6-panel comprehensive data overview
- **Model Evaluation**: Predictions vs actuals + residuals plots
- **Feature Importance**: Horizontal bar charts for Random Forest models
- **High-Quality Output**: 300 DPI PNG files for presentations

### Customization
- **Configuration File**: Easy parameter modification
- **Modular Design**: Independent functions for each analysis step
- **Extensible Architecture**: Easy to add new models or features

## 🚀 Getting Started

1. **Clone/Download** the project files
2. **Install Dependencies**: `pip install -r requirements.txt`
3. **Test Installation**: `python test_installation.py`
4. **Run Demo**: `python demo_run.py`
5. **Customize**: Modify `config.py` as needed
6. **Run Full Analysis**: `python energy_optimization.py`

## 🔍 Troubleshooting

### Common Issues
- **Import Errors**: Run `python test_installation.py` to identify missing packages
- **Memory Issues**: Reduce dataset size in `config.py`
- **Download Failures**: Project automatically falls back to synthetic data
- **Plot Display Issues**: Check matplotlib backend configuration

### Support
- Check the `README.md` for detailed setup instructions
- Review error messages in the console output
- Ensure Python 3.8+ is installed
- Verify all dependencies are properly installed

## 📊 Expected Outputs

After successful execution, you'll find in the `results/` folder:
- **6 comprehensive data analysis plots**
- **Model performance comparison charts**
- **Feature importance visualizations**
- **Detailed insights report with recommendations**

The project provides a complete end-to-end solution for energy consumption optimization using machine learning, with professional-grade visualizations and comprehensive analysis capabilities.

