"""
Backtest Metrics Calculator
Calculates trading performance metrics
"""

import pandas as pd
import numpy as np
from typing import Dict
import logging

logger = logging.getLogger(__name__)


class BacktestMetrics:
    """Calculate backtesting performance metrics"""
    
    def __init__(self):
        pass
    
    def calculate_metrics(self, backtest_df: pd.DataFrame) -> Dict:
        """
        Calculate all backtest metrics
        
        Args:
            backtest_df: DataFrame from strategy execution
            
        Returns:
            Dictionary of metrics
        """
        initial_value = backtest_df['total_value'].iloc[0]
        final_value = backtest_df['total_value'].iloc[-1]
        
        # Total return
        total_return = (final_value - initial_value) / initial_value
        
        # Annualized return (assuming ~252 trading days per year)
        num_days = len(backtest_df)
        years = num_days / 252
        annualized_return = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0
        
        # Win rate
        trades = backtest_df[backtest_df['trade_action'].isin(['BUY', 'SELL'])]
        buy_trades = backtest_df[backtest_df['trade_action'] == 'BUY']
        num_trades = len(buy_trades)
        
        winning_trades = 0
        if num_trades > 0:
            for i in range(len(buy_trades)):
                buy_idx = buy_trades.index[i]
                # Find next sell
                next_sells = trades[(trades.index > buy_idx) & (trades['trade_action'] == 'SELL')]
                if len(next_sells) > 0:
                    sell_idx = next_sells.index[0]
                    if backtest_df.loc[sell_idx, 'total_value'] > backtest_df.loc[buy_idx, 'total_value']:
                        winning_trades += 1
        
        win_rate = winning_trades / num_trades if num_trades > 0 else 0
        
        # Max drawdown
        rolling_max = backtest_df['total_value'].expanding().max()
        drawdown = (backtest_df['total_value'] - rolling_max) / rolling_max
        max_drawdown = drawdown.min()
        
        # Volatility
        returns = backtest_df['returns'].dropna()
        strategy_volatility = returns.std() * np.sqrt(252)  # Annualized
        
        # Sharpe ratio (assuming 0% risk-free rate)
        sharpe_ratio = annualized_return / strategy_volatility if strategy_volatility > 0 else 0
        
        # Buy & Hold comparison
        if 'bnh_value' in backtest_df.columns:
            bnh_return = (
                (backtest_df['bnh_value'].iloc[-1] - backtest_df['bnh_value'].iloc[0]) /
                backtest_df['bnh_value'].iloc[0]
            )
            outperformance = total_return - bnh_return
        else:
            bnh_return = None
            outperformance = None
        
        metrics = {
            'initial_capital': initial_value,
            'final_value': final_value,
            'total_return': total_return,
            'total_return_pct': total_return * 100,
            'annualized_return': annualized_return,
            'annualized_return_pct': annualized_return * 100,
            'num_trades': num_trades,
            'winning_trades': winning_trades,
            'win_rate': win_rate,
            'win_rate_pct': win_rate * 100,
            'max_drawdown': max_drawdown,
            'max_drawdown_pct': max_drawdown * 100,
            'volatility': strategy_volatility,
            'sharpe_ratio': sharpe_ratio,
            'buy_hold_return': bnh_return,
            'buy_hold_return_pct': bnh_return * 100 if bnh_return else None,
            'outperformance': outperformance,
            'outperformance_pct': outperformance * 100 if outperformance else None
        }
        
        return metrics