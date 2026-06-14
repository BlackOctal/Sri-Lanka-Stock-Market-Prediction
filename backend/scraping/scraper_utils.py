"""
Utility functions for web scraping
"""

import re
from typing import Optional
import logging

logger = logging.getLogger(__name__)


def clean_ticker(ticker: str) -> str:
    """Clean and standardize ticker symbol"""
    if not ticker:
        return ""
    
    # Remove whitespace
    ticker = ticker.strip().upper()
    
    # CSE tickers often end with .N0000
    if not ticker.endswith('.N0000') and '.' not in ticker:
        ticker = f"{ticker}.N0000"
    
    return ticker


def extract_number_from_text(text: str) -> Optional[float]:
    """Extract numeric value from text with various formats"""
    if not text:
        return None
    
    try:
        # Remove common non-numeric characters
        cleaned = re.sub(r'[^\d\.\-]', '', text)
        return float(cleaned)
    except (ValueError, AttributeError):
        return None


def is_valid_stock_data(stock: dict) -> bool:
    """Validate stock data dictionary"""
    required_fields = ['ticker', 'last_price']
    
    for field in required_fields:
        if field not in stock or stock[field] is None:
            return False
    
    # Price should be positive
    if stock['last_price'] <= 0:
        return False
    
    return True


def format_large_number(num: float) -> str:
    """Format large numbers for display (millions, billions)"""
    if num >= 1_000_000_000:
        return f"{num / 1_000_000_000:.2f}B"
    elif num >= 1_000_000:
        return f"{num / 1_000_000:.2f}M"
    elif num >= 1_000:
        return f"{num / 1_000:.2f}K"
    else:
        return f"{num:.2f}"