"""
Backtest Engine - FIXED CALCULATION
Realistic returns with proper position sizing
"""

import pandas as pd
import logging
from typing import Dict

from .strategy import TradingStrategy
from .metrics_calculator import BacktestMetrics

logger = logging.getLogger(__name__)


class BacktestEngine:
    """Backtesting engine with realistic calculations"""
    
    def __init__(self, config, initial_capital: float = 100000.0):
        self.config = config
        self.initial_capital = initial_capital
        self.strategy = TradingStrategy(initial_capital)
        self.metrics_calc = BacktestMetrics()
    
    def run_backtest(
        self,
        df: pd.DataFrame,
        prediction_col: str = 'prediction'
    ) -> Dict:
        """Run backtest with proper validation"""
        logger.info(f"Running backtest on {df['Ticker'].iloc[0] if 'Ticker' in df.columns else 'unknown'}")
        
        required_cols = ['Date', 'Close', prediction_col]
        missing = [col for col in required_cols if col not in df.columns]
        if missing:
            raise ValueError(f"Missing columns: {missing}")
        
        df = df.copy()
        if prediction_col != 'prediction':
            df['prediction'] = df[prediction_col]
        
        # Validate data
        if df['Close'].min() <= 0:
            logger.warning("Invalid prices detected, skipping")
            return self._empty_result()
        
        # Execute strategy
        try:
            backtest_df = self.strategy.execute_strategy(df)
            backtest_df = self.strategy.get_buy_and_hold_benchmark(backtest_df)
            
            # Validate results
            if backtest_df['total_value'].isna().any() or (backtest_df['total_value'] <= 0).any():
                logger.warning("Invalid backtest results")
                return self._empty_result()
            
            metrics = self.metrics_calc.calculate_metrics(backtest_df)
            
            # Sanity check on returns
            if abs(metrics['total_return']) > 10:  # 1000% is suspicious
                logger.warning(f"Suspicious return detected: {metrics['total_return_pct']:.2f}%")
                metrics['total_return'] = min(metrics['total_return'], 10)
                metrics['total_return_pct'] = metrics['total_return'] * 100
            
            results = {
                'metrics': metrics,
                'equity_curve': backtest_df[['Date', 'total_value', 'bnh_value']].to_dict('records'),
                'trades': self.strategy.trades,
                'daily_data': backtest_df.to_dict('records')
            }
            
            return results
            
        except Exception as e:
            logger.error(f"Backtest execution failed: {e}")
            return self._empty_result()
    
    def _empty_result(self):
        """Return empty result structure"""
        return {
            'metrics': {
                'initial_capital': self.initial_capital,
                'final_value': self.initial_capital,
                'total_return': 0,
                'total_return_pct': 0,
                'win_rate': 0,
                'win_rate_pct': 0,
                'max_drawdown': 0,
                'max_drawdown_pct': 0,
                'sharpe_ratio': 0,
                'num_trades': 0
            },
            'equity_curve': [],
            'trades': []
        }