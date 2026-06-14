"""
Helper Utilities
"""

import os
import pandas as pd
import numpy as np


def ensure_dir(directory: str):
    """Create directory if it doesn't exist"""
    if not os.path.exists(directory):
        os.makedirs(directory)


def format_percentage(value: float, decimals: int = 2) -> str:
    """Format value as percentage"""
    return f"{value * 100:.{decimals}f}%"


def calculate_returns(prices: pd.Series) -> pd.Series:
    """Calculate returns from prices"""
    return prices.pct_change()


def calculate_log_returns(prices: pd.Series) -> pd.Series:
    """Calculate log returns"""
    return np.log(prices / prices.shift(1))


def safe_divide(numerator, denominator, default=0):
    """Safe division with default for zero denominator"""
    try:
        return numerator / denominator if denominator != 0 else default
    except:
        return default