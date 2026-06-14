"""
Trading Strategy - FIXED
Proper position sizing and realistic returns
"""

import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


class TradingStrategy:
    """Fixed trading strategy with realistic calculations"""
    
    def __init__(self, initial_capital: float = 100000.0):
        self.initial_capital = initial_capital
        self.max_position_size = 0.95  # Use max 95% of capital per trade
    
    def execute_strategy(self, df: pd.DataFrame) -> pd.DataFrame:
        """Execute strategy with realistic position sizing"""
        df = df.copy().sort_values('Date').reset_index(drop=True)
        
        df['position'] = 0
        df['cash'] = self.initial_capital
        df['holdings'] = 0.0
        df['total_value'] = self.initial_capital
        df['returns'] = 0.0
        df['trade_action'] = 'HOLD'
        
        cash = self.initial_capital
        position = 0
        self.trades = []
        
        for i in range(len(df)):
            current_price = df.loc[i, 'Close']
            
            # Validate price
            if pd.isna(current_price) or current_price <= 0:
                df.loc[i, 'cash'] = cash
                df.loc[i, 'position'] = position
                df.loc[i, 'holdings'] = 0
                df.loc[i, 'total_value'] = cash
                continue
            
            prediction = df.loc[i, 'prediction']
            
            # BUY signal and no position
            if prediction == 1 and position == 0 and cash > 0:
                # Use max 95% of cash
                investment = cash * self.max_position_size
                shares_to_buy = int(investment / current_price)
                
                if shares_to_buy > 0:
                    cost = shares_to_buy * current_price
                    position = shares_to_buy
                    cash -= cost
                    df.loc[i, 'trade_action'] = 'BUY'
                    
                    self.trades.append({
                        'date': df.loc[i, 'Date'],
                        'action': 'BUY',
                        'price': current_price,
                        'shares': shares_to_buy,
                        'value': cost
                    })
            
            # SELL signal or holding position
            elif position > 0:
                proceeds = position * current_price
                cash += proceeds
                df.loc[i, 'trade_action'] = 'SELL'
                
                self.trades.append({
                    'date': df.loc[i, 'Date'],
                    'action': 'SELL',
                    'price': current_price,
                    'shares': position,
                    'value': proceeds
                })
                
                position = 0
            
            # Record state
            df.loc[i, 'position'] = position
            df.loc[i, 'cash'] = cash
            df.loc[i, 'holdings'] = position * current_price
            df.loc[i, 'total_value'] = cash + (position * current_price)
            
            if i > 0:
                prev_value = df.loc[i-1, 'total_value']
                if prev_value > 0:
                    df.loc[i, 'returns'] = (df.loc[i, 'total_value'] - prev_value) / prev_value
        
        return df
    
    def get_buy_and_hold_benchmark(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate buy-and-hold benchmark"""
        df = df.copy().sort_values('Date').reset_index(drop=True)
        
        initial_price = df.loc[0, 'Close']
        if initial_price > 0:
            shares = int((self.initial_capital * self.max_position_size) / initial_price)
            df['bnh_value'] = (shares * df['Close']) + (self.initial_capital * (1 - self.max_position_size))
            df['bnh_returns'] = df['bnh_value'].pct_change()
        else:
            df['bnh_value'] = self.initial_capital
            df['bnh_returns'] = 0
        
        return df