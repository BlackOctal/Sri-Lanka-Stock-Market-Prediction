"""
Custom Data Loader for CSE Dataset
Handles your specific CSV format
"""

import pandas as pd
import numpy as np
from datetime import datetime
import logging
from typing import Tuple

logger = logging.getLogger(__name__)


class DataLoader:
    """Load and validate stock market dataset - Custom CSE Format"""
    
    def __init__(self, config):
        self.config = config
        
    def load_data(self) -> pd.DataFrame:
        """
        Load CSV data with your specific format:
        
        Your columns:
        - Company (use as Ticker)
        - Date High (use as Date)
        - High (Rs.)
        - Date Low
        - Low (Rs.)
        - Closing (Rs.) (use as Close)
        - Trades(No.) (use as TradeVolume)
        - Shares(No.) (use as ShareVolume)
        - Turnover(Rs.)
        - Last Traded
        - Days Traded
        """
        try:
            logger.info(f"Loading data from {self.config.RAW_DATA_FILE}")
            
            # Read CSV
            df = pd.read_csv(self.config.RAW_DATA_FILE)
            
            logger.info(f"Original columns: {list(df.columns)}")
            logger.info(f"Loaded {len(df)} rows")
            
            # CUSTOM MAPPING for your exact CSV format
            df = self._transform_to_standard_format(df)
            
            logger.info(f"After transformation: {len(df)} rows, {len(df.columns)} columns")
            logger.info(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
            logger.info(f"Unique stocks: {df['Ticker'].nunique()}")
            
            # Validate required columns
            self._validate_columns(df)
            
            # Sort by ticker and date
            df = df.sort_values(['Ticker', 'Date']).reset_index(drop=True)
            
            # Basic cleaning
            df = self._clean_data(df)
            
            return df
            
        except FileNotFoundError:
            logger.error(f"Data file not found: {self.config.RAW_DATA_FILE}")
            raise
        except Exception as e:
            logger.error(f"Error loading data: {e}", exc_info=True)
            raise
    
    def _transform_to_standard_format(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform your specific CSV format to standard format
        """
        logger.info("Transforming to standard format...")
        
        # Create new DataFrame with standard columns
        transformed = pd.DataFrame()
        
        # 1. Ticker (from Company)
        transformed['Ticker'] = df['Company'].str.strip()
        
        # 2. Date (from Date High - this appears to be the trading date)
        transformed['Date'] = pd.to_datetime(df['Date High'], format='%Y-%m-%d', errors='coerce')
        
        # 3. High
        transformed['High'] = df['High (Rs.)']
        
        # 4. Low
        transformed['Low'] = df['Low (Rs.)']
        
        # 5. Close (from Closing)
        transformed['Close'] = df['Closing (Rs.)']
        
        # 6. Open - NOT IN YOUR DATA
        # Strategy: Use previous day's close, or if first day, use Close
        # We'll handle this after grouping by ticker
        
        # 7. TradeVolume
        transformed['TradeVolume'] = df['Trades(No.)']
        
        # 8. ShareVolume
        transformed['ShareVolume'] = df['Shares(No.)']
        
        # 9. Turnover
        transformed['Turnover'] = df['Turnover(Rs.)']
        
        # 10. CompanyID - Generate from Ticker
        ticker_to_id = {ticker: f'C{i:04d}' 
                        for i, ticker in enumerate(transformed['Ticker'].unique())}
        transformed['CompanyID'] = transformed['Ticker'].map(ticker_to_id)
        
        # Handle Open price (missing in your data)
        logger.info("Synthesizing Open prices (not in original data)...")
        
        # Group by ticker and calculate
        def add_open_price(group):
            # Use previous close as open, or current close for first day
            group = group.sort_values('Date')
            group['Open'] = group['Close'].shift(1)
            # Fill first day with close price
            group['Open'] = group['Open'].fillna(group['Close'])
            return group
        
        transformed = transformed.groupby('Ticker', group_keys=False).apply(add_open_price)
        
        # Reorder columns to standard format
        standard_cols = [
            'CompanyID', 'Ticker', 'Date', 'Open', 'High', 'Low', 'Close',
            'TradeVolume', 'ShareVolume', 'Turnover'
        ]
        
        transformed = transformed[standard_cols]
        
        logger.info("✅ Transformation complete")
        logger.info(f"   Tickers: {transformed['Ticker'].nunique()}")
        logger.info(f"   Date range: {transformed['Date'].min()} to {transformed['Date'].max()}")
        
        return transformed
    
    def _validate_columns(self, df: pd.DataFrame):
        """Validate that all required columns exist"""
        required_columns = [
            'CompanyID', 'Ticker', 'Date', 'Open', 'High', 'Low', 
            'Close', 'TradeVolume', 'ShareVolume', 'Turnover'
        ]
        
        missing = set(required_columns) - set(df.columns)
        
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        
        logger.info("✅ All required columns present")
    
    def _clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Basic data cleaning"""
        initial_rows = len(df)
        
        # Remove rows with missing critical values
        df = df.dropna(subset=['Date', 'Ticker', 'Close'])
        
        # Remove rows with non-positive prices
        price_cols = ['Open', 'High', 'Low', 'Close']
        for col in price_cols:
            df = df[df[col] > 0]
        
        # Remove rows with invalid high-low relationship
        df = df[df['High'] >= df['Low']]
        df = df[df['High'] >= df['Close']]
        df = df[df['Low'] <= df['Close']]
        df = df[df['High'] >= df['Open']]
        df = df[df['Low'] <= df['Open']]
        
        # Fill missing volumes with 0
        df['TradeVolume'] = df['TradeVolume'].fillna(0)
        df['ShareVolume'] = df['ShareVolume'].fillna(0)
        df['Turnover'] = df['Turnover'].fillna(0)
        
        # Remove duplicates
        df = df.drop_duplicates(subset=['Ticker', 'Date'], keep='last')
        
        removed_rows = initial_rows - len(df)
        logger.info(f"Cleaned data: removed {removed_rows} rows ({removed_rows/initial_rows*100:.1f}%)")
        
        # Show sample
        logger.info(f"\nSample of processed data:")
        logger.info(f"\n{df.head(3)}")
        
        return df
    
    def get_train_test_data(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split data into train, validation, and test sets"""
        df = self.load_data()
        
        train_df = df[
            (df['Date'] >= self.config.TRAIN_START) & 
            (df['Date'] <= self.config.TRAIN_END)
        ]
        
        val_df = df[
            (df['Date'] >= self.config.VAL_START) & 
            (df['Date'] <= self.config.VAL_END)
        ]
        
        test_df = df[
            (df['Date'] >= self.config.TEST_START) & 
            (df['Date'] <= self.config.TEST_END)
        ]
        
        logger.info(f"\n📊 Data Splits:")
        logger.info(f"Train set: {len(train_df)} rows ({train_df['Date'].min()} to {train_df['Date'].max()})")
        logger.info(f"Validation set: {len(val_df)} rows ({val_df['Date'].min()} to {val_df['Date'].max()})")
        logger.info(f"Test set: {len(test_df)} rows ({test_df['Date'].min()} to {test_df['Date'].max()})")
        
        if len(train_df) == 0:
            logger.warning("⚠️  Train set is empty! Your data might not cover 2007-2018.")
            logger.warning(f"   Your data range: {df['Date'].min()} to {df['Date'].max()}")
            logger.warning("   Adjusting date ranges...")
            
            # Auto-adjust to your data range
            min_date = df['Date'].min()
            max_date = df['Date'].max()
            
            total_days = (max_date - min_date).days
            train_days = int(total_days * 0.6)
            val_days = int(total_days * 0.2)
            
            train_end = min_date + pd.Timedelta(days=train_days)
            val_end = train_end + pd.Timedelta(days=val_days)
            
            train_df = df[df['Date'] <= train_end]
            val_df = df[(df['Date'] > train_end) & (df['Date'] <= val_end)]
            test_df = df[df['Date'] > val_end]
            
            logger.info(f"\n📊 Adjusted Data Splits (60/20/20):")
            logger.info(f"Train: {len(train_df)} rows ({train_df['Date'].min()} to {train_df['Date'].max()})")
            logger.info(f"Val: {len(val_df)} rows ({val_df['Date'].min()} to {val_df['Date'].max()})")
            logger.info(f"Test: {len(test_df)} rows ({test_df['Date'].min()} to {test_df['Date'].max()})")
        
        return train_df, val_df, test_df