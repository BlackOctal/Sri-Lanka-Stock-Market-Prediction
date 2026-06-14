"""
Evaluation Metrics Module
Calculates all required metrics: Accuracy, Precision, Recall, F1, AUC-ROC
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import logging
from typing import Dict

logger = logging.getLogger(__name__)


class MetricsCalculator:
    """Calculate all evaluation metrics"""
    
    def __init__(self):
        pass
    
    def calculate_all_metrics(
        self, 
        y_true: np.ndarray, 
        y_pred: np.ndarray, 
        y_proba: np.ndarray = None
    ) -> Dict:
        """
        Calculate all evaluation metrics
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Prediction probabilities (optional)
            
        Returns:
            Dictionary of metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0),
        }
        
        # AUC-ROC requires probabilities
        if y_proba is not None:
            try:
                # Use probability of positive class
                if len(y_proba.shape) > 1:
                    y_proba_pos = y_proba[:, 1]
                else:
                    y_proba_pos = y_proba
                
                metrics['auc_roc'] = roc_auc_score(y_true, y_proba_pos)
            except Exception as e:
                logger.warning(f"Could not calculate AUC-ROC: {e}")
                metrics['auc_roc'] = None
        else:
            metrics['auc_roc'] = None
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        metrics['confusion_matrix'] = cm.tolist()
        
        # Calculate TN, FP, FN, TP
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            metrics['true_negatives'] = int(tn)
            metrics['false_positives'] = int(fp)
            metrics['false_negatives'] = int(fn)
            metrics['true_positives'] = int(tp)
            
            # Specificity
            metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        return metrics
    
    def get_classification_report(
        self, 
        y_true: np.ndarray, 
        y_pred: np.ndarray
    ) -> Dict:
        """Get detailed classification report"""
        report = classification_report(
            y_true, 
            y_pred, 
            target_names=['SELL', 'BUY'],
            output_dict=True,
            zero_division=0
        )
        return report
    
    def calculate_metrics_by_period(
        self,
        df: pd.DataFrame,
        y_true_col: str,
        y_pred_col: str,
        period_col: str
    ) -> pd.DataFrame:
        """
        Calculate metrics for different time periods
        
        Args:
            df: DataFrame with predictions
            y_true_col: Column name for true labels
            y_pred_col: Column name for predictions
            period_col: Column for grouping (e.g., 'Year', 'Month')
            
        Returns:
            DataFrame with metrics per period
        """
        results = []
        
        for period in df[period_col].unique():
            period_df = df[df[period_col] == period]
            
            metrics = self.calculate_all_metrics(
                period_df[y_true_col].values,
                period_df[y_pred_col].values
            )
            
            metrics[period_col] = period
            results.append(metrics)
        
        return pd.DataFrame(results)
    
    def calculate_trading_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict:
        """
        Calculate trading-specific metrics
        
        Args:
            y_true: True labels (1 = price up, 0 = price down)
            y_pred: Predicted labels (1 = BUY, 0 = SELL)
            
        Returns:
            Trading metrics
        """
        # Win rate = correctly predicted BUYs / total predicted BUYs
        buy_mask = y_pred == 1
        
        if buy_mask.sum() > 0:
            win_rate = (y_true[buy_mask] == 1).sum() / buy_mask.sum()
        else:
            win_rate = 0
        
        # Signal counts
        total_signals = len(y_pred)
        buy_signals = buy_mask.sum()
        sell_signals = total_signals - buy_signals
        
        return {
            'win_rate': win_rate,
            'total_signals': int(total_signals),
            'buy_signals': int(buy_signals),
            'sell_signals': int(sell_signals),
            'buy_signal_ratio': buy_signals / total_signals if total_signals > 0 else 0
        }