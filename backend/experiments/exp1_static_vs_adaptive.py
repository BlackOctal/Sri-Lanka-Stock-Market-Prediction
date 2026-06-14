"""
Experiment 1: Static vs Adaptive Model Comparison
FIXED: Works even when adaptive models are not trained
"""

import pandas as pd
import numpy as np
from typing import Dict
import logging

from evaluation.metrics import MetricsCalculator
from evaluation.comparator import ModelComparator

logger = logging.getLogger(__name__)


class Experiment1:
    """Experiment 1: Static vs Adaptive Comparison"""
    
    def __init__(self, config):
        self.config = config
        self.metrics_calc = MetricsCalculator()
        self.comparator = ModelComparator()
    
    def run(
        self,
        static_models: Dict,
        adaptive_models: Dict,
        test_df: pd.DataFrame,
        feature_cols: list
    ) -> Dict:
        """Run static vs adaptive comparison"""
        logger.info("Running Experiment 1: Static vs Adaptive")
        
        X_test = test_df[feature_cols].fillna(0)
        y_test = test_df['target'].values
        
        # Evaluate static models
        static_results = {}
        for model_name, model in static_models.items():
            if not model.is_trained:
                logger.warning(f"Model {model_name} not trained, skipping")
                continue
            
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)
            
            static_results[model.model_name] = {
                'y_true': y_test,
                'y_pred': y_pred,
                'y_proba': y_proba
            }
        
        # Check if adaptive models exist
        has_adaptive = False
        adaptive_results = {}
        
        for model_name, model in adaptive_models.items():
            if not model.is_trained:
                logger.warning(f"Model {model_name} not trained, skipping")
                continue
            
            has_adaptive = True
            # For static test, just use the model as-is
            try:
                y_pred = model.predict(X_test)
                y_proba = model.predict_proba(X_test)
                
                adaptive_results[model.model_name] = {
                    'y_true': y_test,
                    'y_pred': y_pred,
                    'y_proba': y_proba
                }
            except Exception as e:
                logger.error(f"Failed to evaluate {model_name}: {e}")
        
        # Create comparison
        if has_adaptive:
            comparison = self.comparator.compare_static_vs_adaptive(
                static_results,
                adaptive_results
            )
            
            static_f1 = comparison['summary']['static_avg_f1'] if 'summary' in comparison else 0
            adaptive_f1 = comparison['summary']['adaptive_avg_f1'] if 'summary' in comparison else 0
            improvement = ((adaptive_f1 - static_f1) / static_f1 * 100) if static_f1 > 0 else 0
            
            results = {
                'comparison': comparison,
                'improvement_pct': improvement,
                'static_avg_f1': static_f1,
                'adaptive_avg_f1': adaptive_f1,
                'conclusion': self._generate_conclusion(improvement)
            }
        else:
            # No adaptive models - just return static comparison
            logger.warning("No adaptive models available for comparison")
            
            static_metrics = []
            for name, data in static_results.items():
                metrics = self.metrics_calc.calculate_all_metrics(
                    data['y_true'], data['y_pred'], data['y_proba']
                )
                static_metrics.append({
                    'model': name,
                    'f1_score': metrics['f1_score']
                })
            
            static_f1 = np.mean([m['f1_score'] for m in static_metrics])
            
            results = {
                'static_avg_f1': static_f1,
                'adaptive_avg_f1': None,
                'improvement_pct': None,
                'conclusion': 'Adaptive models not trained. Only static models evaluated.',
                'static_models_only': True
            }
        
        logger.info("Experiment 1 complete")
        return results
    
    def _generate_conclusion(self, improvement: float) -> str:
        """Generate conclusion"""
        if improvement > 5:
            return f"Adaptive models show significant improvement ({improvement:.2f}%)"
        elif improvement > 0:
            return f"Adaptive models show modest improvement ({improvement:.2f}%)"
        else:
            return f"Static models perform similarly or better (difference: {improvement:.2f}%)"