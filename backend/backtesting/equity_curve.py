"""
Equity Curve Visualization
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import io
import base64
import logging

logger = logging.getLogger(__name__)


class EquityCurve:
    """Generate equity curve charts"""
    
    def __init__(self):
        pass
    
    def plot_equity_curve(
        self,
        backtest_df: pd.DataFrame,
        save_path: str = None
    ) -> str:
        """
        Plot strategy equity curve vs buy-and-hold
        
        Returns:
            Base64 image or file path
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
        
        # Equity curve
        ax1.plot(
            backtest_df['Date'],
            backtest_df['total_value'],
            label='Strategy',
            linewidth=2,
            color='#2E86AB'
        )
        
        if 'bnh_value' in backtest_df.columns:
            ax1.plot(
                backtest_df['Date'],
                backtest_df['bnh_value'],
                label='Buy & Hold',
                linewidth=2,
                color='#A23B72',
                linestyle='--'
            )
        
        ax1.set_title('Equity Curve', fontweight='bold', fontsize=14)
        ax1.set_xlabel('Date')
        ax1.set_ylabel('Portfolio Value ($)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Drawdown
        rolling_max = backtest_df['total_value'].expanding().max()
        drawdown = (backtest_df['total_value'] - rolling_max) / rolling_max * 100
        
        ax2.fill_between(
            backtest_df['Date'],
            0,
            drawdown,
            color='red',
            alpha=0.3
        )
        ax2.plot(backtest_df['Date'], drawdown, color='red', linewidth=1)
        ax2.set_title('Drawdown', fontweight='bold', fontsize=14)
        ax2.set_xlabel('Date')
        ax2.set_ylabel('Drawdown (%)')
        ax2.grid(True, alpha=0.3)
        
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