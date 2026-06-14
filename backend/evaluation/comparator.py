"""
Model Comparison Module
Compares performance across all models
"""

import pandas as pd
import numpy as np
from typing import Dict, List
import logging

from .metrics import MetricsCalculator

logger = logging.getLogger(__name__)


class ModelComparator:
    """Compare multiple models"""
    
    def __init__(self):
        self.metrics_calc = MetricsCalculator()
    
    def compare_models(
        self,
        results: Dict[str, Dict]
    ) -> pd.DataFrame:
        """
        Compare multiple models
        
        Args:
            results: Dict with model_name -> {y_true, y_pred, y_proba}
            
        Returns:
            DataFrame with comparison metrics
        """
        comparison = []
        
        for model_name, data in results.items():
            metrics = self.metrics_calc.calculate_all_metrics(
                data['y_true'],
                data['y_pred'],
                data.get('y_proba')
            )
            
            metrics['model'] = model_name
            comparison.append(metrics)
        
        df = pd.DataFrame(comparison)
        
        # Reorder columns
        metric_cols = ['accuracy', 'precision', 'recall', 'f1_score', 'auc_roc']
        available_cols = [col for col in metric_cols if col in df.columns]
        df = df[['model'] + available_cols]
        
        # Sort by F1 score
        if 'f1_score' in df.columns:
            df = df.sort_values('f1_score', ascending=False)
        
        return df
    
    def compare_static_vs_adaptive(
        self,
        static_results: Dict,
        adaptive_results: Dict
    ) -> Dict:
        """
        Compare static vs adaptive models
        
        Args:
            static_results: Results from static models
            adaptive_results: Results from adaptive models
            
        Returns:
            Comparison dictionary
        """
        static_df = self.compare_models(static_results)
        adaptive_df = self.compare_models(adaptive_results)
        
        static_avg = {
            'approach': 'Static',
            'avg_accuracy': static_df['accuracy'].mean(),
            'avg_precision': static_df['precision'].mean(),
            'avg_recall': static_df['recall'].mean(),
            'avg_f1': static_df['f1_score'].mean(),
        }
        
        if 'auc_roc' in static_df.columns and static_df['auc_roc'].notna().any():
            static_avg['avg_auc'] = static_df['auc_roc'].mean()
        
        adaptive_avg = {
            'approach': 'Adaptive',
            'avg_accuracy': adaptive_df['accuracy'].mean(),
            'avg_precision': adaptive_df['precision'].mean(),
            'avg_recall': adaptive_df['recall'].mean(),
            'avg_f1': adaptive_df['f1_score'].mean(),
        }
        
        if 'auc_roc' in adaptive_df.columns and adaptive_df['auc_roc'].notna().any():
            adaptive_avg['avg_auc'] = adaptive_df['auc_roc'].mean()
        
        comparison_df = pd.DataFrame([static_avg, adaptive_avg])
        
        return {
            'static_models': static_df.to_dict('records'),
            'adaptive_models': adaptive_df.to_dict('records'),
            'summary': comparison_df.to_dict('records'),
            'winner': 'Adaptive' if adaptive_avg['avg_f1'] > static_avg['avg_f1'] else 'Static'
        }
    
    def rank_models(self, comparison_df: pd.DataFrame) -> pd.DataFrame:
        """
        Rank models by multiple metrics
        
        Args:
            comparison_df: DataFrame from compare_models
            
        Returns:
            DataFrame with rankings
        """
        df = comparison_df.copy()
        
        metric_cols = ['accuracy', 'precision', 'recall', 'f1_score', 'auc_roc']
        available_metrics = [col for col in metric_cols if col in df.columns]
        
        # Calculate rank for each metric (1 = best)
        for metric in available_metrics:
            if df[metric].notna().any():
                df[f'{metric}_rank'] = df[metric].rank(ascending=False)
        
        # Average rank
        rank_cols = [f'{m}_rank' for m in available_metrics if f'{m}_rank' in df.columns]
        if rank_cols:
            df['avg_rank'] = df[rank_cols].mean(axis=1)
            df = df.sort_values('avg_rank')
        
        return df