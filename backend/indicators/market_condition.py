"""
Market Condition Indicator
Classifies market as STABLE, MODERATE, or HIGH volatility
"""

import pandas as pd
import numpy as np
from typing import Dict, List
import logging

logger = logging.getLogger(__name__)


class MarketConditionIndicator:
    """Detect current market condition based on volatility"""
    
    def __init__(self, config):
        self.config = config
        self.stable_threshold = config.VOLATILITY_STABLE
        self.moderate_threshold = config.VOLATILITY_MODERATE
    
    def calculate_market_condition(
        self, 
        df: pd.DataFrame,
        window: int = 20
    ) -> pd.DataFrame:
        """
        Calculate market condition for each row
        
        Args:
            df: DataFrame with returns
            window: Rolling window for volatility
            
        Returns:
            DataFrame with market_condition column
        """
        df = df.copy()
        
        # Calculate rolling volatility
        if 'daily_return' not in df.columns:
            df['daily_return'] = df['Close'].pct_change()
        
        # Group by ticker for proper rolling calculation
        if 'Ticker' in df.columns:
            df['rolling_volatility'] = df.groupby('Ticker')['daily_return'].transform(
                lambda x: x.rolling(window=window).std()
            )
        else:
            df['rolling_volatility'] = df['daily_return'].rolling(window=window).std()
        
        # Classify condition
        df['market_condition'] = df['rolling_volatility'].apply(
            self._classify_condition
        )
        
        return df
    
    def _classify_condition(self, volatility: float) -> str:
        """Classify volatility into condition"""
        if pd.isna(volatility):
            return 'UNKNOWN'
        
        if volatility < self.stable_threshold:
            return 'STABLE'
        elif volatility < self.moderate_threshold:
            return 'MODERATE'
        else:
            return 'HIGH'
    
    def get_current_condition(
        self, 
        recent_prices: List[float]
    ) -> Dict:
        """
        Get current market condition from recent prices
        
        Args:
            recent_prices: List of recent closing prices (at least 20)
            
        Returns:
            Dictionary with condition info
        """
        if len(recent_prices) < 20:
            return {
                'condition': 'UNKNOWN',
                'volatility': None,
                'message': 'Insufficient data'
            }
        
        # Calculate returns
        prices = np.array(recent_prices)
        returns = np.diff(prices) / prices[:-1]
        
        # Calculate volatility (std of returns)
        volatility = np.std(returns)
        
        condition = self._classify_condition(volatility)
        
        return {
            'condition': condition,
            'volatility': float(volatility),
            'volatility_pct': float(volatility * 100),
            'threshold_stable': self.stable_threshold,
            'threshold_moderate': self.moderate_threshold,
            'description': self._get_condition_description(condition)
        }
    
    def _get_condition_description(self, condition: str) -> str:
        """Get human-readable description"""
        descriptions = {
            'STABLE': 'Low volatility - Market is stable with predictable movements',
            'MODERATE': 'Medium volatility - Market shows moderate fluctuations',
            'HIGH': 'High volatility - Market is highly volatile, exercise caution',
            'UNKNOWN': 'Insufficient data to determine market condition'
        }
        return descriptions.get(condition, 'Unknown condition')
    
    def aggregate_market_condition(self, df: pd.DataFrame) -> Dict:
        """
        Get aggregated market condition across all stocks
        
        Args:
            df: DataFrame with market_condition column
            
        Returns:
            Aggregated condition
        """
        if 'market_condition' not in df.columns:
            df = self.calculate_market_condition(df)
        
        # Get most recent conditions
        latest = df.sort_values('Date').groupby('Ticker').tail(1)
        
        condition_counts = latest['market_condition'].value_counts()
        total = len(latest)
        
        # Determine overall condition (majority vote)
        if len(condition_counts) > 0:
            dominant_condition = condition_counts.index[0]
        else:
            dominant_condition = 'UNKNOWN'
        
        return {
            'overall_condition': dominant_condition,
            'condition_distribution': condition_counts.to_dict(),
            'total_stocks': total,
            'avg_volatility': float(latest['rolling_volatility'].mean())
        }