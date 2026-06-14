"""
Data Validation Utilities
"""

import pandas as pd
from typing import List
import logging

logger = logging.getLogger(__name__)


def validate_dataframe(df: pd.DataFrame, required_columns: List[str]) -> bool:
    """
    Validate DataFrame has required columns
    
    Args:
        df: DataFrame to validate
        required_columns: List of required column names
        
    Returns:
        True if valid, raises ValueError otherwise
    """
    if df is None or len(df) == 0:
        raise ValueError("DataFrame is empty")
    
    missing = set(required_columns) - set(df.columns)
    
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    
    return True


def validate_features(X: pd.DataFrame, expected_features: List[str]) -> bool:
    """
    Validate feature DataFrame
    
    Args:
        X: Feature DataFrame
        expected_features: Expected feature names
        
    Returns:
        True if valid
    """
    if X is None or len(X) == 0:
        raise ValueError("Feature DataFrame is empty")
    
    missing = set(expected_features) - set(X.columns)
    
    if missing:
        logger.warning(f"Missing features: {missing}")
    
    extra = set(X.columns) - set(expected_features)
    
    if extra:
        logger.warning(f"Extra features: {extra}")
    
    return True


def validate_target(y: pd.Series) -> bool:
    """Validate target variable"""
    if y is None or len(y) == 0:
        raise ValueError("Target is empty")
    
    unique_values = y.unique()
    
    if not set(unique_values).issubset({0, 1}):
        raise ValueError(f"Target must be binary (0/1), got: {unique_values}")
    
    return True