#!/usr/bin/env python3
"""
Demo script for Energy Consumption Optimization Project
=====================================================

This script runs the complete analysis pipeline automatically without user input.
Perfect for demonstrations and testing.
"""

from energy_optimization import EnergyConsumptionOptimizer
import matplotlib.pyplot as plt

def run_demo():
    """Run the complete energy optimization demo."""
    print("🚀 Starting Energy Consumption Optimization Demo...")
    print("="*60)
    
    # Create optimizer instance
    optimizer = EnergyConsumptionOptimizer()
    
    try:
        # Step 1: Download/Generate data
        optimizer.download_dataset()
        
        # Step 2: Preprocess data
        optimizer.preprocess_data()
        
        # Step 3: Exploratory analysis
        optimizer.perform_exploratory_analysis()
        
        # Step 4: Train models
        optimizer.train_models()
        
        # Step 5: Skip hyperparameter tuning for demo (use default models)
        print("\n⏭️  Skipping hyperparameter tuning for demo...")
        
        # Step 6: Evaluate models
        optimizer.evaluate_models()
        
        # Step 7: Create evaluation plots
        optimizer.create_evaluation_plots()
        
        # Step 8: Analyze feature importance
        optimizer.analyze_feature_importance()
        
        # Step 9: Generate insights report
        optimizer.generate_insights_report()
        
        print("\n🎉 Demo completed successfully!")
        print("📁 Check the 'results/' folder for all generated files:")
        print("   - exploratory_analysis.png")
        print("   - model_evaluation.png")
        print("   - feature_importance.png")
        print("   - insights_report.txt")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error during demo: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    # Close any existing plots
    plt.close('all')
    
    # Run the demo
    success = run_demo()
    
    if success:
        print("\n✅ Demo completed successfully!")
        print("🔋 The Energy Consumption Optimization project is ready to use!")
    else:
        print("\n❌ Demo encountered errors. Please check the output above.")
