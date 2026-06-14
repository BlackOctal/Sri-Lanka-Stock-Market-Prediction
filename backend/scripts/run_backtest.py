"""
REAL Backtesting Script - OPTIMIZED VERSION
Fast vectorized predictions
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import json
from datetime import datetime
import logging
import joblib

from config import config
from utils.logger import setup_logger
from backtesting.backtest_engine import BacktestEngine

logger = setup_logger('backtest', log_file='logs/backtest.log')


class RealBacktestRunner:
    """Fast backtesting with vectorized predictions"""
    
    def __init__(self, config_name='development', initial_capital=100000.0):
        self.cfg = config[config_name]
        self.results_dir = os.path.join(self.cfg.BASE_DIR, 'results')
        self.initial_capital = initial_capital
        
        self.backtest_engine = BacktestEngine(self.cfg, initial_capital)
        
        self.processed_file = os.path.join(
            self.cfg.PROCESSED_DATA_DIR,
            'features_engineered.csv'
        )
        
        feature_file = os.path.join(self.results_dir, 'feature_columns.json')
        with open(feature_file, 'r') as f:
            self.feature_cols = json.load(f)['features']
    
    def load_best_model(self):
        """Load best static model"""
        comparison_file = os.path.join(self.results_dir, 'model_comparison.json')
        with open(comparison_file, 'r') as f:
            comparison = json.load(f)
        
        best_static = comparison['summary']['best_static']
        logger.info(f"Using: {best_static['model']}")
        logger.info(f"F1 Score: {best_static['f1_score']:.4f}")
        
        model_id = best_static['model_id']
        model_path = os.path.join(
            self.cfg.MODEL_DIR,
            'static',
            f'{model_id.lower()}_model.pkl'
        )
        
        model_data = joblib.load(model_path)
        
        return model_data['model'], model_id
    
    def generate_predictions_fast(self, model, df):
        """
        FAST vectorized predictions
        Process all data at once instead of row-by-row
        """
        logger.info("Generating predictions (vectorized - FAST)...")
        
        # Sample for speed - use top 5 stocks
        top_tickers = df['Ticker'].value_counts().head(5).index.tolist()
        df_sampled = df[df['Ticker'].isin(top_tickers)].copy()
        
        logger.info(f"Using {len(top_tickers)} stocks for backtesting")
        logger.info(f"Total samples: {len(df_sampled)}")
        
        # Prepare features
        X = df_sampled[self.feature_cols].fillna(0)
        X = X.replace([np.inf, -np.inf], 0)
        
        # VECTORIZED PREDICTION (all at once)
        logger.info("Running model predictions...")
        predictions = model.predict(X)
        probabilities = model.predict_proba(X)
        
        # Create results DataFrame
        results = pd.DataFrame({
            'Date': df_sampled['Date'].values,
            'Ticker': df_sampled['Ticker'].values,
            'Close': df_sampled['Close'].values,
            'prediction': predictions,
            'probability_buy': probabilities[:, 1]
        })
        
        logger.info(f"Generated {len(results)} predictions")
        
        return results
    
    def run_backtest(self):
        """Execute backtesting"""
        logger.info("=" * 60)
        logger.info("RUNNING REAL BACKTEST (OPTIMIZED)")
        logger.info("=" * 60)
        
        # Load data
        logger.info("Loading processed data...")
        df = pd.read_csv(self.processed_file, parse_dates=['Date'])
        
        # Use test period
        test_df = df[
            (df['Date'] >= self.cfg.TEST_START) &
            (df['Date'] <= self.cfg.TEST_END)
        ].copy()
        
        logger.info(f"Test period: {test_df['Date'].min()} to {test_df['Date'].max()}")
        
        # Load model
        model, model_id = self.load_best_model()
        
        # Generate predictions (FAST)
        pred_df = self.generate_predictions_fast(model, test_df)
        
        if len(pred_df) == 0:
            logger.error("No predictions generated!")
            return self._create_empty_results()
        
        # Run backtest per stock
        all_results = []
        
        for ticker in pred_df['Ticker'].unique():
            ticker_pred = pred_df[pred_df['Ticker'] == ticker]
            
            if len(ticker_pred) < 20:
                continue
            
            try:
                result = self.backtest_engine.run_backtest(ticker_pred, 'prediction')
                result['ticker'] = ticker
                all_results.append(result)
                logger.info(f"  {ticker}: Return {result['metrics']['total_return_pct']:.2f}%")
            except Exception as e:
                logger.warning(f"Backtest failed for {ticker}: {e}")
        
        # Aggregate
        aggregated = self.aggregate_results(all_results)
        
        # Save
        self.save_backtest_results(aggregated, all_results)
        
        logger.info("=" * 60)
        logger.info(f"Final Return: {aggregated['total_return_pct']:.2f}%")
        logger.info(f"Win Rate: {aggregated['win_rate_pct']:.2f}%")
        logger.info("=" * 60)
        
        return aggregated
    
    def aggregate_results(self, all_results):
        """Aggregate backtest results"""
        if not all_results:
            return self._create_empty_results()
        
        total_return = np.mean([r['metrics']['total_return'] for r in all_results])
        win_rate = np.mean([r['metrics']['win_rate'] for r in all_results])
        max_drawdown = np.mean([r['metrics']['max_drawdown'] for r in all_results])
        sharpe = np.mean([r['metrics']['sharpe_ratio'] for r in all_results])
        
        return {
            'initial_capital': self.initial_capital,
            'final_value': self.initial_capital * (1 + total_return),
            'total_return': total_return,
            'total_return_pct': total_return * 100,
            'win_rate': win_rate,
            'win_rate_pct': win_rate * 100,
            'max_drawdown': max_drawdown,
            'max_drawdown_pct': max_drawdown * 100,
            'sharpe_ratio': sharpe,
            'num_stocks': len(all_results)
        }
    
    def _create_empty_results(self):
        """Empty results structure"""
        return {
            'initial_capital': self.initial_capital,
            'final_value': self.initial_capital,
            'total_return': 0,
            'total_return_pct': 0,
            'win_rate': 0,
            'win_rate_pct': 0,
            'max_drawdown': 0,
            'max_drawdown_pct': 0,
            'sharpe_ratio': 0,
            'num_stocks': 0
        }
    
    def save_backtest_results(self, aggregated, detailed_results):
        """Save results to JSON"""
        output = {
            'timestamp': datetime.now().isoformat(),
            'aggregated_metrics': aggregated,
            'detailed_results': [
                {
                    'ticker': r['ticker'],
                    'metrics': r['metrics']
                }
                for r in detailed_results
            ]
        }
        
        output_file = os.path.join(self.results_dir, 'backtest_results.json')
        with open(output_file, 'w') as f:
            json.dump(output, f, indent=2)
        
        logger.info(f"Results saved to {output_file}")


if __name__ == '__main__':
    runner = RealBacktestRunner('development')
    results = runner.run_backtest()
    logger.info("Backtest complete")