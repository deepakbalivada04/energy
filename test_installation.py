#!/usr/bin/env python3
"""
Test script to verify Energy Consumption Optimization Project installation
======================================================================

This script tests that all required dependencies are properly installed
and the project can run without errors.
"""

import sys
import importlib

def test_imports():
    """Test that all required packages can be imported."""
    print("🔍 Testing package imports...")
    
    required_packages = [
        'pandas',
        'numpy', 
        'sklearn',
        'matplotlib',
        'seaborn',
        'requests'
    ]
    
    failed_imports = []
    
    for package in required_packages:
        try:
            if package == 'sklearn':
                importlib.import_module('sklearn')
            else:
                importlib.import_module(package)
            print(f"   ✅ {package}")
        except ImportError as e:
            print(f"   ❌ {package}: {e}")
            failed_imports.append(package)
    
    if failed_imports:
        print(f"\n❌ Failed to import: {', '.join(failed_imports)}")
        print("Please install missing packages using: pip install -r requirements.txt")
        return False
    else:
        print("\n✅ All required packages imported successfully!")
        return True

def test_project_import():
    """Test that the main project module can be imported."""
    print("\n🔍 Testing project module import...")
    
    try:
        from energy_optimization import EnergyConsumptionOptimizer
        print("   ✅ EnergyConsumptionOptimizer imported successfully!")
        return True
    except ImportError as e:
        print(f"   ❌ Failed to import project module: {e}")
        return False

def test_basic_functionality():
    """Test basic functionality of the project."""
    print("\n🔍 Testing basic functionality...")
    
    try:
        from energy_optimization import EnergyConsumptionOptimizer
        
        # Create instance
        optimizer = EnergyConsumptionOptimizer()
        print("   ✅ EnergyConsumptionOptimizer instance created")
        
        # Test synthetic data generation
        data = optimizer._generate_synthetic_data()
        print(f"   ✅ Synthetic data generated: {len(data)} rows")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Basic functionality test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("🧪 Energy Consumption Optimization Project - Installation Test")
    print("="*60)
    
    tests_passed = 0
    total_tests = 3
    
    # Test 1: Package imports
    if test_imports():
        tests_passed += 1
    
    # Test 2: Project module import
    if test_project_import():
        tests_passed += 1
    
    # Test 3: Basic functionality
    if test_basic_functionality():
        tests_passed += 1
    
    # Summary
    print("\n" + "="*60)
    print(f"📊 Test Results: {tests_passed}/{total_tests} tests passed")
    
    if tests_passed == total_tests:
        print("🎉 All tests passed! The project is ready to use.")
        print("\nTo run the project:")
        print("   python energy_optimization.py")
        print("   or")
        print("   python demo_run.py")
    else:
        print("❌ Some tests failed. Please check the errors above.")
        print("\nCommon solutions:")
        print("   1. Install dependencies: pip install -r requirements.txt")
        print("   2. Check Python version (requires Python 3.8+)")
        print("   3. Ensure you're in the correct directory")
    
    return tests_passed == total_tests

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

