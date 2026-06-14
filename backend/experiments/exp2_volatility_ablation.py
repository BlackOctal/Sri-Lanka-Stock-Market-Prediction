"""
Experiment 2: Volatility Feature Ablation Study
Test model performance with and without volatility features
"""

import pandas as pd
import numpy as np
from typing import Dict, List
import logging

from models.static_models import StaticRandomForest
from evaluation.metrics import MetricsCalculator

logger = logging.getLogger(__name__)


class Experiment2:
    """Experiment 2: Volatility Feature Ablation"""
    
    def __init__(self, config):
        self.config = config
        self.metrics_calc = MetricsCalculator()
    
    def run(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        all_features: List[str]
    ) -> Dict:
        """
        Run ablation study
        
        Args:
            train_df: Training dataset
            test_df: Test dataset
            all_features: All feature columns
            
        Returns:
            Ablation results
        """
        logger.info("Running Experiment 2: Volatility Ablation")
        
        # Identify volatility features
        volatility_features = [
            f for f in all_features 
            if any(keyword in f for keyword in [
                'volatility', 'atr', 'hl_spread', 'std'
            ])
        ]
        
        logger.info(f"Volatility features: {volatility_features}")
        
        # Features without volatility
        non_volatility_features = [
            f for f in all_features if f not in volatility_features
        ]
        
        # Train model WITH volatility features
        logger.info("Training with volatility features...")
        model_with = StaticRandomForest(self.config)
        
        X_train_with = train_df[all_features].fillna(0)
        y_train = train_df['target']
        model_with.train(X_train_with, y_train)
        
        X_test_with = test_df[all_features].fillna(0)
        y_test = test_df['target']
        
        y_pred_with = model_with.predict(X_test_with)
        y_proba_with = model_with.predict_proba(X_test_with)
        
        metrics_with = self.metrics_calc.calculate_all_metrics(
            y_test, y_pred_with, y_proba_with
        )
        
        # Train model WITHOUT volatility features
        logger.info("Training without volatility features...")
        model_without = StaticRandomForest(self.config)
        
        X_train_without = train_df[non_volatility_features].fillna(0)
        model_without.train(X_train_without, y_train)
        
        X_test_without = test_df[non_volatility_features].fillna(0)
        
        y_pred_without = model_without.predict(X_test_without)
        y_proba_without = model_without.predict_proba(X_test_without)
        
        metrics_without = self.metrics_calc.calculate_all_metrics(
            y_test, y_pred_without, y_proba_without
        )
        
        # Calculate impact
        f1_with = metrics_with['f1_score']
        f1_without = metrics_without['f1_score']
        f1_impact = ((f1_with - f1_without) / f1_without) * 100
        
        results = {
            'with_volatility': metrics_with,
            'without_volatility': metrics_without,
            'volatility_features': volatility_features,
            'num_volatility_features': len(volatility_features),
            'f1_impact_pct': f1_impact,
            'conclusion': self._generate_conclusion(f1_impact)
        }
        
        logger.info(f"Experiment 2 complete. F1 impact: {f1_impact:.2f}%")
        
        return results
    
    def _generate_conclusion(self, impact: float) -> str:
        """Generate conclusion"""
        if impact > 5:
            return (f"Volatility features significantly improve performance ({impact:.2f}%). "
                   "These features are critical for stock prediction in volatile markets.")
        elif impact > 0:
            return (f"Volatility features provide modest improvement ({impact:.2f}%). "
                   "They add value but are not the dominant signal.")
        else:
            return (f"Volatility features do not improve performance ({impact:.2f}%). "
                   "The model may be overfitting or these features are redundant.")