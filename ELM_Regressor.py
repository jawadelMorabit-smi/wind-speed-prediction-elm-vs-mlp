"""
ELM (Extreme Learning Machine) Regressor for Wind Speed Prediction
This script implements an ELM regressor to predict hourly wind speed
based on the previous 10 time steps.

Author: jaouad El Morabit
Date: 8 May 2026
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from io import StringIO
import time


class ELMRegressor:
    """
    Extreme Learning Machine (ELM) Regressor
    A fast learning algorithm for single-hidden layer feedforward neural networks
    """
    
    def __init__(self, n_hidden=100, activation='sigmoid'):
        """
        Initialize the ELM Regressor
        
        Parameters:
        -----------
        n_hidden : int
            Number of hidden neurons in the network
        activation : str
            Activation function ('sigmoid', 'relu', 'tanh')
        """
        self.n_hidden = n_hidden
        self.activation = activation
        self.W = None  # Input weights
        self.b = None  # Bias
        self.beta = None  # Output weights
        self.train_time = 0
        
    def _activate(self, x):
        """Apply activation function to hidden layer output"""
        if self.activation == 'sigmoid':
            return 1 / (1 + np.exp(-x))
        elif self.activation == 'relu':
            return np.maximum(0, x)
        elif self.activation == 'tanh':
            return np.tanh(x)
        else:
            return x
    
    def fit(self, X, y):
        """
        Train the ELM regressor
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Training feature matrix
        y : array-like, shape (n_samples,)
            Training target values
        """
        start_time = time.time()
        
        n_samples, n_features = X.shape
        
        # Initialize input weights and biases randomly
        self.W = np.random.uniform(-1, 1, (n_features, self.n_hidden))
        self.b = np.random.uniform(-1, 1, (self.n_hidden,))
        
        # Compute hidden layer output
        H = self._activate(np.dot(X, self.W) + self.b)
        
        # Compute output weights using Moore-Penrose pseudo-inverse
        H_pinv = np.linalg.pinv(H)
        self.beta = np.dot(H_pinv, y.reshape(-1, 1))
        
        self.train_time = time.time() - start_time
        
    def predict(self, X):
        """
        Make predictions using the trained ELM
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Feature matrix for prediction
            
        Returns:
        --------
        predictions : array, shape (n_samples,)
            Predicted values
        """
        H = self._activate(np.dot(X, self.W) + self.b)
        return np.dot(H, self.beta).flatten()


def load_wind_data():
    """Load wind speed data from file or embedded string"""
    wind_data_str =np.loadtxt('windSpeedData.txt')
    return np.loadtxt(StringIO(wind_data_str))


def main():
    """Main execution function"""
    
    print("=" * 80)
    print("WIND SPEED PREDICTION USING EXTREME LEARNING MACHINE (ELM)")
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
    
    # Train ELM
    print("\n[4] Training ELM Regressor...")
    elm_model = ELMRegressor(n_hidden=50, activation='sigmoid')
    elm_model.fit(X_train, y_train)
    print(f"    - Training completed in {elm_model.train_time:.4f} seconds")
    print(f"    - Hidden neurons: 50")
    print(f"    - Activation function: Sigmoid")
    
    # Make predictions
    print("\n[5] Making predictions...")
    y_pred_train = elm_model.predict(X_train)
    y_pred_test = elm_model.predict(X_test)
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
    axes[0, 0].scatter(y_test, y_pred_test, alpha=0.6, s=30)
    axes[0, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    axes[0, 0].set_xlabel('Actual Wind Speed (m/s)')
    axes[0, 0].set_ylabel('ELM Predicted (m/s)')
    axes[0, 0].set_title(f'ELM: Actual vs Predicted (R² = {test_r2:.4f})')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Residuals
    residuals = y_test - y_pred_test
    axes[0, 1].scatter(y_pred_test, residuals, alpha=0.6, s=30)
    axes[0, 1].axhline(y=0, color='r', linestyle='--', lw=2)
    axes[0, 1].set_xlabel('Predicted Values (m/s)')
    axes[0, 1].set_ylabel('Residuals (m/s)')
    axes[0, 1].set_title(f'Residual Plot (MAE = {test_mae:.4f})')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Time series predictions
    test_indices = np.arange(len(y_test))
    axes[1, 0].plot(test_indices, y_test, 'ko-', label='Actual', linewidth=2, markersize=3)
    axes[1, 0].plot(test_indices, y_pred_test, 'b^--', label='ELM Predictions', linewidth=1.5, markersize=3)
    axes[1, 0].set_xlabel('Sample Index')
    axes[1, 0].set_ylabel('Wind Speed (m/s)')
    axes[1, 0].set_title('Test Set: Actual vs Predicted Values')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Error distribution
    axes[1, 1].hist(residuals, bins=20, edgecolor='black', alpha=0.7)
    axes[1, 1].set_xlabel('Residuals (m/s)')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Distribution of Residuals')
    axes[1, 1].axvline(x=0, color='r', linestyle='--', lw=2)
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('ELM_Results.png', dpi=300, bbox_inches='tight')
    print("    - Visualization saved as 'ELM_Results.png'")
    
    print("\n" + "=" * 80)
    print("EXECUTION COMPLETED SUCCESSFULLY")
    print("=" * 80)
    
    return {
        'model': elm_model,
        'metrics': {
            'train': {'mse': train_mse, 'rmse': train_rmse, 'mae': train_mae, 'r2': train_r2},
            'test': {'mse': test_mse, 'rmse': test_rmse, 'mae': test_mae, 'r2': test_r2}
        },
        'predictions': {'train': y_pred_train, 'test': y_pred_test},
        'data': {'X_train': X_train, 'X_test': X_test, 'y_train': y_train, 'y_test': y_test}
    }


if __name__ == '__main__':
    results = main()
