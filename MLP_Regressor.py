"""
MLP (Multi-Layer Perceptron) Regressor for Wind Speed Prediction
This script implements an MLP neural network to predict hourly wind speed
based on the previous 10 time steps using scikit-learn.

Author: Student
Date: May 2026
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from io import StringIO
import time


def load_wind_data():
    """Load wind speed data from embedded string"""
    wind_data_str = np.loadtxt('windSpeedData.txt')
    
    return np.loadtxt(StringIO(wind_data_str))


def main():
    """Main execution function"""
    
    print("=" * 80)
    print("WIND SPEED PREDICTION USING MULTI-LAYER PERCEPTRON (MLP)")
    print("=" * 80)
    
    # Set random seeds for reproducibility
    np.random.seed(42)
    
    # Load data
    print("\n[1] Loading wind speed data...")
    wind_data = load_wind_data()
    print(f"    - Total data points: {len(wind_data)}")
    print(f"    - Data range: [{wind_data.min():.3f}, {wind_data.max():.3f}]")
    print(f"    - Mean wind speed: {wind_data.mean():.3f} m/s")
    
    # Create training samples
    print("\n[2] Creating training samples (10-step window)...")
    X = []
    y = []
    for i in range(len(wind_data) - 10):
        X.append(wind_data[i:i+10])
        y.append(wind_data[i+10])
    X = np.array(X)
    y = np.array(y)
    print(f"    - Total samples created: {len(X)}")
    print(f"    - Feature shape: {X.shape}")
    print(f"    - Target shape: {y.shape}")
    
    # Split data
    print("\n[3] Splitting data (80% train, 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"    - Training samples: {len(X_train)}")
    print(f"    - Testing samples: {len(X_test)}")
    
    # Train MLP
    print("\n[4] Training MLP Regressor...")
    start_time = time.time()
    mlp_model = MLPRegressor(
        hidden_layer_sizes=(50, 25),
        max_iter=500,
        activation='relu',
        solver='adam',
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=50
    )
    mlp_model.fit(X_train, y_train)
    train_time = time.time() - start_time
    
    print(f"    - Training completed in {train_time:.4f} seconds")
    print(f"    - Number of iterations: {mlp_model.n_iter_}")
    print(f"    - Hidden layer sizes: (50, 25)")
    print(f"    - Activation function: ReLU")
    print(f"    - Solver: Adam")
    
    # Make predictions
    print("\n[5] Making predictions...")
    y_pred_train = mlp_model.predict(X_train)
    y_pred_test = mlp_model.predict(X_test)
    print(f"    - Training predictions range: [{y_pred_train.min():.3f}, {y_pred_train.max():.3f}]")
    print(f"    - Testing predictions range: [{y_pred_test.min():.3f}, {y_pred_test.max():.3f}]")
    
    # Evaluate model
    print("\n[6] Evaluating model performance...")
    
    train_mse = mean_squared_error(y_train, y_pred_train)
    train_rmse = np.sqrt(train_mse)
    train_mae = mean_absolute_error(y_train, y_pred_train)
    train_r2 = r2_score(y_train, y_pred_train)
    
    test_mse = mean_squared_error(y_test, y_pred_test)
    test_rmse = np.sqrt(test_mse)
    test_mae = mean_absolute_error(y_test, y_pred_test)
    test_r2 = r2_score(y_test, y_pred_test)
    
    print("\n    TRAINING SET METRICS:")
    print(f"        MSE:  {train_mse:.6f}")
    print(f"        RMSE: {train_rmse:.6f}")
    print(f"        MAE:  {train_mae:.6f}")
    print(f"        R²:   {train_r2:.6f}")
    
    print("\n    TEST SET METRICS:")
    print(f"        MSE:  {test_mse:.6f}")
    print(f"        RMSE: {test_rmse:.6f}")
    print(f"        MAE:  {test_mae:.6f}")
    print(f"        R²:   {test_r2:.6f}")
    
    # Create visualization
    print("\n[7] Creating visualization...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Predictions vs Actual
    axes[0, 0].scatter(y_test, y_pred_test, alpha=0.6, s=30, color='red', edgecolors='darkred')
    axes[0, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    axes[0, 0].set_xlabel('Actual Wind Speed (m/s)')
    axes[0, 0].set_ylabel('MLP Predicted (m/s)')
    axes[0, 0].set_title(f'MLP: Actual vs Predicted (R² = {test_r2:.4f})')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Residuals
    residuals = y_test - y_pred_test
    axes[0, 1].scatter(y_pred_test, residuals, alpha=0.6, s=30, color='red', edgecolors='darkred')
    axes[0, 1].axhline(y=0, color='r', linestyle='--', lw=2)
    axes[0, 1].set_xlabel('Predicted Values (m/s)')
    axes[0, 1].set_ylabel('Residuals (m/s)')
    axes[0, 1].set_title(f'Residual Plot (MAE = {test_mae:.4f})')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Time series predictions
    test_indices = np.arange(len(y_test))
    axes[1, 0].plot(test_indices, y_test, 'ko-', label='Actual', linewidth=2, markersize=3)
    axes[1, 0].plot(test_indices, y_pred_test, 'rs--', label='MLP Predictions', linewidth=1.5, markersize=3)
    axes[1, 0].set_xlabel('Sample Index')
    axes[1, 0].set_ylabel('Wind Speed (m/s)')
    axes[1, 0].set_title('Test Set: Actual vs Predicted Values')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Error distribution
    axes[1, 1].hist(residuals, bins=20, edgecolor='black', alpha=0.7, color='red')
    axes[1, 1].set_xlabel('Residuals (m/s)')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Distribution of Residuals')
    axes[1, 1].axvline(x=0, color='r', linestyle='--', lw=2)
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('MLP_Results.png', dpi=300, bbox_inches='tight')
    print("    - Visualization saved as 'MLP_Results.png'")
    
    print("\n" + "=" * 80)
    print("EXECUTION COMPLETED SUCCESSFULLY")
    print("=" * 80)
    
    return {
        'model': mlp_model,
        'metrics': {
            'train': {'mse': train_mse, 'rmse': train_rmse, 'mae': train_mae, 'r2': train_r2},
            'test': {'mse': test_mse, 'rmse': test_rmse, 'mae': test_mae, 'r2': test_r2}
        },
        'predictions': {'train': y_pred_train, 'test': y_pred_test},
        'data': {'X_train': X_train, 'X_test': X_test, 'y_train': y_train, 'y_test': y_test}
    }


if __name__ == '__main__':
    results = main()
