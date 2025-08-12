from config.logger import create_logger
import pandas as pd
from typing import Union, Optional
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, explained_variance_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
import json
import os
import joblib
import numpy as np

os.makedirs("reports/", exist_ok=True)
os.makedirs("artifacts/", exist_ok=True)

class RegressionModel:
    def __init__(self):
        self.logger = create_logger(__name__)
        
    def _preprocess_features(self, X, scaler_type=None):
        """Handle categorical features and scaling"""
        # Convert object columns to categorical
        categorical_cols = X.select_dtypes(include=['object', 'category']).columns
        numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns
        
        # Initialize transformers
        scaler = None
        encoder = None
        
        # Apply scaling to numerical features
        if scaler_type == 'standard':
            scaler = StandardScaler()
            X[numerical_cols] = scaler.fit_transform(X[numerical_cols])
        elif scaler_type == 'minmax':
            scaler = MinMaxScaler()
            X[numerical_cols] = scaler.fit_transform(X[numerical_cols])
        
        # One-hot encode categorical features
        if not categorical_cols.empty:
            encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
            encoded_cols = encoder.fit_transform(X[categorical_cols])
            encoded_df = pd.DataFrame(encoded_cols, 
                                    columns=encoder.get_feature_names_out(categorical_cols))
            X = pd.concat([X[numerical_cols], encoded_df], axis=1)
        
        return X, scaler, encoder
        
    def train(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        model_type: str = 'linear',
        test_size: float = 0.2,
        random_state: Optional[int] = None,
        scaler_type: Optional[str] = None,
        **kwargs
    ) -> dict:
        """
        Trains a regression model and returns evaluation metrics.
        
        Args:
            X: Features for training
            y: Target variable
            model_type: Type of regression model
            test_size: Proportion for test split
            random_state: Random seed
            scaler_type: Type of scaler to apply
            **kwargs: Model-specific parameters
            
        Returns:
            Dictionary containing evaluation metrics
        """
        try:
            # Check if target is numeric
            if not pd.api.types.is_numeric_dtype(y):
                raise ValueError("Target variable must be numeric for regression")
            
            # Preprocess features
            X_processed, scaler, encoder = self._preprocess_features(X.copy(), scaler_type)
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X_processed, y, test_size=test_size, random_state=random_state
            )
            
            # Initialize model
            models = {
                'linear': LinearRegression,
                'lasso': Lasso,
                'ridge': Ridge,
                'random_forest': RandomForestRegressor,
                'gradient_boosting': GradientBoostingRegressor,
                'svr': SVR,
                'decision_tree': DecisionTreeRegressor
            }
            
            if model_type not in models:
                raise ValueError(f"Unsupported model type: {model_type}")
                
            model = models[model_type](**kwargs)
            
            # Train model
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            # Calculate metrics
            metrics = {
                'mse': mean_squared_error(y_test, y_pred),
                'r2': r2_score(y_test, y_pred),
                'mae': mean_absolute_error(y_test, y_pred),
                'explained_variance': explained_variance_score(y_test, y_pred)
            }
            
            # Save artifacts
            self._save_artifacts(model_type, model, scaler, encoder, metrics, {
                'model_type': model_type,
                'test_size': test_size,
                'random_state': random_state,
                'scaler_type': scaler_type,
                'features': list(X.columns)
            })
            
            return metrics
            
        except Exception as e:
            self.logger.error(f"Error in regression training: {str(e)}")
            raise
            
    def _save_artifacts(self, model_type, model, scaler, encoder, metrics, config):
        """Helper method to save models, scalers, and reports."""
        # Save model
        model_path = f"artifacts/{model_type}_model.pkl"
        joblib.dump(model, model_path)
        
        # Save scaler if exists
        if scaler:
            scaler_path = f"artifacts/{model_type}_scaler.pkl"
            joblib.dump(scaler, scaler_path)
        
        # Save encoder if exists
        if encoder:
            encoder_path = f"artifacts/{model_type}_encoder.pkl"
            joblib.dump(encoder, encoder_path)
        
        # Save metrics
        metrics_path = f"reports/{model_type}_metrics.json"
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=4)
        
        # Save config
        config_path = f"artifacts/{model_type}_config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=4)