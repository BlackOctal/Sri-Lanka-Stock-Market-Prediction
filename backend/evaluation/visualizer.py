"""
Evaluation Visualization
Generates charts for model performance
"""

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import Dict, List
import io
import base64
import logging

logger = logging.getLogger(__name__)


class EvaluationVisualizer:
    """Generate evaluation charts"""
    
    def __init__(self):
        sns.set_style('whitegrid')
        self.colors = sns.color_palette('husl', 10)
    
    def plot_model_comparison(
        self,
        comparison_df: pd.DataFrame,
        save_path: str = None
    ) -> str:
        """
        Plot comparison of models across metrics
        
        Returns:
            Base64 encoded image or saves to file
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
        
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        
        for idx, metric in enumerate(metrics):
            ax = axes[idx // 2, idx % 2]
            
            if metric in comparison_df.columns:
                comparison_df.plot(
                    x='model',
                    y=metric,
                    kind='bar',
                    ax=ax,
                    legend=False,
                    color=self.colors[idx]
                )
                ax.set_title(metric.replace('_', ' ').title(), fontweight='bold')
                ax.set_xlabel('')
                ax.set_ylabel('Score')
                ax.set_ylim([0, 1])
                ax.tick_params(axis='x', rotation=45)
                
                # Add value labels on bars
                for container in ax.containers:
                    ax.bar_label(container, fmt='%.3f')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            return save_path
        else:
            # Convert to base64
            buffer = io.BytesIO()
            plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
            buffer.seek(0)
            image_base64 = base64.b64encode(buffer.read()).decode()
            plt.close()
            return f"data:image/png;base64,{image_base64}"
    
    def plot_confusion_matrix(
        self,
        confusion_matrix: np.ndarray,
        model_name: str,
        save_path: str = None
    ) -> str:
        """Plot confusion matrix"""
        fig, ax = plt.subplots(figsize=(8, 6))
        
        sns.heatmap(
            confusion_matrix,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=['SELL', 'BUY'],
            yticklabels=['SELL', 'BUY'],
            ax=ax
        )
        
        ax.set_title(f'Confusion Matrix - {model_name}', fontweight='bold')
        ax.set_ylabel('True Label')
        ax.set_xlabel('Predicted Label')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            return save_path
        else:
            buffer = io.BytesIO()
            plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
            buffer.seek(0)
            image_base64 = base64.b64encode(buffer.read()).decode()
            plt.close()
            return f"data:image/png;base64,{image_base64}"
    
    def plot_metrics_over_time(
        self,
        metrics_df: pd.DataFrame,
        metric_name: str,
        time_col: str = 'Year',
        save_path: str = None
    ) -> str:
        """Plot metrics evolution over time"""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        if 'model' in metrics_df.columns:
            # Multiple models
            for model in metrics_df['model'].unique():
                model_df = metrics_df[metrics_df['model'] == model]
                ax.plot(
                    model_df[time_col],
                    model_df[metric_name],
                    marker='o',
                    label=model,
                    linewidth=2
                )
        else:
            # Single model
            ax.plot(
                metrics_df[time_col],
                metrics_df[metric_name],
                marker='o',
                linewidth=2,
                color=self.colors[0]
            )
        
        ax.set_title(f'{metric_name.replace("_", " ").title()} Over Time', 
                     fontweight='bold', fontsize=14)
        ax.set_xlabel(time_col)
        ax.set_ylabel(metric_name.replace('_', ' ').title())
        ax.set_ylim([0, 1])
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            return save_path
        else:
            buffer = io.BytesIO()
            plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
            buffer.seek(0)
            image_base64 = base64.b64encode(buffer.read()).decode()
            plt.close()
            return f"data:image/png;base64,{image_base64}"
    
    def plot_feature_importance(
        self,
        importance_df: pd.DataFrame,
        top_n: int = 20,
        save_path: str = None
    ) -> str:
        """Plot feature importance"""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        top_features = importance_df.head(top_n)
        
        ax.barh(range(len(top_features)), top_features['importance'])
        ax.set_yticks(range(len(top_features)))
        ax.set_yticklabels(top_features['feature'])
        ax.set_xlabel('Importance')
        ax.set_title(f'Top {top_n} Feature Importance', fontweight='bold')
        ax.invert_yaxis()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            return save_path
        else:
            buffer = io.BytesIO()
            plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight')
            buffer.seek(0)
            image_base64 = base64.b64encode(buffer.read()).decode()
            plt.close()
            return f"data:image/png;base64,{image_base64}"