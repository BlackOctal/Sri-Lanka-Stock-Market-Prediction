"""
Volatility Detector
Advanced volatility analysis and detection
"""

import pandas as pd
import numpy as np
from typing import Dict, List
import logging

logger = logging.getLogger(__name__)


class VolatilityDetector:
    """Detect volatility patterns and anomalies"""
    
    def __init__(self, config):
        self.config = config
    
    def detect_volatility_regime_changes(
        self, 
        df: pd.DataFrame,
        window: int = 20,
        threshold: float = 2.0
    ) -> pd.DataFrame:
        """
        Detect significant changes in volatility regime
        
        Args:
            df: DataFrame with returns
            window: Rolling window
            threshold: Standard deviations for regime change
            
        Returns:
            DataFrame with regime change indicators
        """
        df = df.copy()
        
        if 'daily_return' not in df.columns:
            df['daily_return'] = df['Close'].pct_change()
        
        # Calculate rolling volatility
        df['volatility'] = df['daily_return'].rolling(window=window).std()
        
        # Calculate volatility of volatility
        df['vol_of_vol'] = df['volatility'].rolling(window=window).std()
        
        # Detect regime changes (volatility spikes)
        df['volatility_zscore'] = (
            (df['volatility'] - df['volatility'].rolling(window=window).mean()) /
            df['volatility'].rolling(window=window).std()
        )
        
        df['regime_change'] = np.abs(df['volatility_zscore']) > threshold
        
        return df
    
    def calculate_realized_volatility(
        self,
        df: pd.DataFrame,
        windows: List[int] = [5, 10, 20, 60]
    ) -> pd.DataFrame:
        """
        Calculate realized volatility over multiple windows
        
        Args:
            df: DataFrame with returns
            windows: List of window sizes
            
        Returns:
            DataFrame with volatility measures
        """
        df = df.copy()
        
        if 'daily_return' not in df.columns:
            df['daily_return'] = df['Close'].pct_change()
        
        for window in windows:
            # Standard deviation (annualized)
            df[f'realized_vol_{window}d'] = (
                df['daily_return'].rolling(window=window).std() * np.sqrt(252)
            )
        
        return df
    
    def detect_volatility_clusters(
        self,
        df: pd.DataFrame,
        window: int = 20,
        cluster_threshold: float = 0.6
    ) -> Dict:
        """
        Detect volatility clustering (GARCH effect)
        
        Args:
            df: DataFrame with returns
            window: Window for analysis
            cluster_threshold: Correlation threshold for clustering
            
        Returns:
            Clustering analysis
        """
        if 'daily_return' not in df.columns:
            df['daily_return'] = df['Close'].pct_change()
        
        # Calculate squared returns (proxy for volatility)
        squared_returns = df['daily_return'] ** 2
        
        # Calculate autocorrelation of squared returns
        autocorr = squared_returns.autocorr(lag=1)
        
        is_clustered = autocorr > cluster_threshold
        
        return {
            'is_clustered': bool(is_clustered),
            'autocorrelation': float(autocorr),
            'threshold': cluster_threshold,
            'interpretation': (
                'High volatility clustering detected - volatility persists' 
                if is_clustered 
                else 'Low volatility clustering - volatility is random'
            )
        }