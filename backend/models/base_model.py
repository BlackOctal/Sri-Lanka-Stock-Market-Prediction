"""
Base Model Interface
All models inherit from this class
"""

from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator
import joblib
import os
import logging

logger = logging.getLogger(__name__)


class BaseModel(ABC):
    """Abstract base class for all prediction models"""
    
    def __init__(self, config, model_name: str):
        self.config = config
        self.model_name = model_name
        self.model = None
        self.is_trained = False
        self.feature_names = None
    
    @abstractmethod
    def build_model(self) -> BaseEstimator:
        """Build and return sklearn model"""
        pass
    
    def train(self, X_train: pd.DataFrame, y_train: pd.Series):
        """
        Train the model
        
        Args:
            X_train: Training features
            y_train: Training targets
        """
        logger.info(f"Training {self.model_name}...")
        
        self.feature_names = X_train.columns.tolist()
        
        if self.model is None:
            self.model = self.build_model()
        
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        logger.info(f"{self.model_name} training complete")
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions
        
        Args:
            X: Features
            
        Returns:
            Predicted classes
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        return self.model.predict(X)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Get prediction probabilities
        
        Args:
            X: Features
            
        Returns:
            Prediction probabilities
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        return self.model.predict_proba(X)
    
    def save(self, filepath: str):
        """Save model to disk"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        model_data = {
            'model': self.model,
            'model_name': self.model_name,
            'feature_names': self.feature_names,
            'is_trained': self.is_trained
        }
        
        joblib.dump(model_data, filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load(self, filepath: str):
        """Load model from disk"""
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.model_name = model_data['model_name']
        self.feature_names = model_data['feature_names']
        self.is_trained = model_data['is_trained']
        
        logger.info(f"Model loaded from {filepath}")
    
    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance (if available)"""
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        if hasattr(self.model, 'feature_importances_'):
            importance = pd.DataFrame({
                'feature': self.feature_names,
                'importance': self.model.feature_importances_
            })
            return importance.sort_values('importance', ascending=False)
        elif hasattr(self.model, 'coef_'):
            importance = pd.DataFrame({
                'feature': self.feature_names,
                'importance': np.abs(self.model.coef_[0])
            })
            return importance.sort_values('importance', ascending=False)
        else:
            logger.warning("Model does not support feature importance")
            return None