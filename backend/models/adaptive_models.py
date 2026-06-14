"""
Adaptive Models (M4, M5, M6)
Retrained each year with expanding window
"""

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import pandas as pd
import logging
from typing import Dict, List

from .base_model import BaseModel

logger = logging.getLogger(__name__)


class AdaptiveLogisticRegression(BaseModel):
    """M4: Logistic Regression (Adaptive)"""
    
    def __init__(self, config):
        super().__init__(config, "Logistic Regression (Adaptive)")
        self.yearly_models = {}
    
    def build_model(self):
        """Build logistic regression with scaling"""
        return Pipeline([
            ('scaler', StandardScaler()),
            ('classifier', LogisticRegression(
                max_iter=1000,
                random_state=self.config.RANDOM_STATE,
                n_jobs=self.config.N_JOBS,
                class_weight='balanced'
            ))
        ])
    
    def train_adaptive(self, windows: List[Dict]):
        """
        Train model for each adaptive window
        
        Args:
            windows: List of training windows from DataSplitter
        """
        logger.info(f"Starting adaptive training for {self.model_name}...")
        
        for window in windows:
            year = window['test_year']
            train_df = window['train_df']
            
            logger.info(f"Training for year {year}...")
            
            # Build new model for this year
            model = self.build_model()
            
            # Get features and target
            feature_cols = [col for col in train_df.columns 
                          if col not in ['CompanyID', 'Ticker', 'Date', 'Open', 
                                       'High', 'Low', 'Close', 'TradeVolume', 
                                       'ShareVolume', 'Turnover', 'target']]
            
            X = train_df[feature_cols].fillna(0)
            y = train_df['target']
            
            # Train
            model.fit(X, y)
            
            # Store
            self.yearly_models[year] = {
                'model': model,
                'feature_names': feature_cols
            }
            
            logger.info(f"Year {year} training complete")
        
        self.is_trained = True
    
    def predict_for_year(self, X: pd.DataFrame, year: int):
        """Predict using specific year's model"""
        if year not in self.yearly_models:
            raise ValueError(f"No model trained for year {year}")
        
        model_data = self.yearly_models[year]
        return model_data['model'].predict(X)
    
    def predict_proba_for_year(self, X: pd.DataFrame, year: int):
        """Get probabilities using specific year's model"""
        if year not in self.yearly_models:
            raise ValueError(f"No model trained for year {year}")
        
        model_data = self.yearly_models[year]
        return model_data['model'].predict_proba(X)


class AdaptiveRandomForest(BaseModel):
    """M5: Random Forest (Adaptive)"""
    
    def __init__(self, config):
        super().__init__(config, "Random Forest (Adaptive)")
        self.yearly_models = {}
    
    def build_model(self):
        """Build random forest classifier"""
        return RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=20,
            min_samples_leaf=10,
            random_state=self.config.RANDOM_STATE,
            n_jobs=self.config.N_JOBS,
            class_weight='balanced'
        )
    
    def train_adaptive(self, windows: List[Dict]):
        """Train model for each adaptive window"""
        logger.info(f"Starting adaptive training for {self.model_name}...")
        
        for window in windows:
            year = window['test_year']
            train_df = window['train_df']
            
            logger.info(f"Training for year {year}...")
            
            model = self.build_model()
            
            feature_cols = [col for col in train_df.columns 
                          if col not in ['CompanyID', 'Ticker', 'Date', 'Open', 
                                       'High', 'Low', 'Close', 'TradeVolume', 
                                       'ShareVolume', 'Turnover', 'target']]
            
            X = train_df[feature_cols].fillna(0)
            y = train_df['target']
            
            model.fit(X, y)
            
            self.yearly_models[year] = {
                'model': model,
                'feature_names': feature_cols
            }
            
            logger.info(f"Year {year} training complete")
        
        self.is_trained = True
    
    def predict_for_year(self, X: pd.DataFrame, year: int):
        """Predict using specific year's model"""
        if year not in self.yearly_models:
            raise ValueError(f"No model trained for year {year}")
        
        model_data = self.yearly_models[year]
        return model_data['model'].predict(X)
    
    def predict_proba_for_year(self, X: pd.DataFrame, year: int):
        """Get probabilities using specific year's model"""
        if year not in self.yearly_models:
            raise ValueError(f"No model trained for year {year}")
        
        model_data = self.yearly_models[year]
        return model_data['model'].predict_proba(X)


class AdaptiveGradientBoosting(BaseModel):
    """M6: Gradient Boosting (Adaptive)"""
    
    def __init__(self, config):
        super().__init__(config, "Gradient Boosting (Adaptive)")
        self.yearly_models = {}
    
    def build_model(self):
        """Build gradient boosting classifier"""
        return GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            min_samples_split=20,
            min_samples_leaf=10,
            random_state=self.config.RANDOM_STATE
        )
    
    def train_adaptive(self, windows: List[Dict]):
        """Train model for each adaptive window"""
        logger.info(f"Starting adaptive training for {self.model_name}...")
        
        for window in windows:
            year = window['test_year']
            train_df = window['train_df']
            
            logger.info(f"Training for year {year}...")
            
            model = self.build_model()
            
            feature_cols = [col for col in train_df.columns 
                          if col not in ['CompanyID', 'Ticker', 'Date', 'Open', 
                                       'High', 'Low', 'Close', 'TradeVolume', 
                                       'ShareVolume', 'Turnover', 'target']]
            
            X = train_df[feature_cols].fillna(0)
            y = train_df['target']
            
            model.fit(X, y)
            
            self.yearly_models[year] = {
                'model': model,
                'feature_names': feature_cols
            }
            
            logger.info(f"Year {year} training complete")
        
        self.is_trained = True
    
    def predict_for_year(self, X: pd.DataFrame, year: int):
        """Predict using specific year's model"""
        if year not in self.yearly_models:
            raise ValueError(f"No model trained for year {year}")
        
        model_data = self.yearly_models[year]
        return model_data['model'].predict(X)
    
    def predict_proba_for_year(self, X: pd.DataFrame, year: int):
        """Get probabilities using specific year's model"""
        if year not in self.yearly_models:
            raise ValueError(f"No model trained for year {year}")
        
        model_data = self.yearly_models[year]
        return model_data['model'].predict_proba(X)