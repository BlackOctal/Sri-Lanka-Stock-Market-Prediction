"""
CSV Inspector - Check your dataset structure
"""

import pandas as pd
import os
import sys

def inspect_csv(filepath):
    """Inspect CSV file structure"""
    
    print("=" * 60)
    print("CSV INSPECTOR")
    print("=" * 60)
    
    if not os.path.exists(filepath):
        print(f"❌ File not found: {filepath}")
        print("\nExpected location: backend/data/raw/cse_data_2007_2024.csv")
        print("\nDo you have the dataset? (y/n)")
        response = input().lower()
        
        if response != 'y':
            print("\n⚠️  You need a dataset first!")
            print("\nOption 1: Get real CSE data")
            print("Option 2: Generate sample data (for development)")
            print("\nGenerate sample data now? (y/n)")
            
            if input().lower() == 'y':
                generate_sample_data()
            return False
        return False
    
    print(f"\n✅ File found: {filepath}")
    print(f"File size: {os.path.getsize(filepath) / 1024 / 1024:.2f} MB")
    
    # Read first few rows
    df = pd.read_csv(filepath, nrows=5)
    
    print(f"\n📊 Dataset Info:")
    print(f"Columns ({len(df.columns)}): {list(df.columns)}")
    print(f"\nFirst 3 rows:")
    print(df.head(3))
    
    print(f"\nColumn types:")
    print(df.dtypes)
    
    # Check for required columns
    required = ['Ticker', 'Open', 'High', 'Low', 'Close']
    date_variants = ['Date', 'DATE', 'TradeDate', 'Trade Date', 'date', 'TradingDate']
    
    print(f"\n🔍 Column Check:")
    
    # Find date column
    date_col = None
    for col in df.columns:
        if any(variant.lower() in col.lower() for variant in date_variants):
            date_col = col
            print(f"✅ Date column found: '{col}'")
            break
    
    if not date_col:
        print(f"❌ No date column found!")
        print(f"   Available columns: {list(df.columns)}")
        print(f"   Please rename your date column to 'Date'")
        return False
    
    for col in required:
        if col in df.columns:
            print(f"✅ {col}")
        else:
            # Check for variants
            found = False
            for df_col in df.columns:
                if col.lower() in df_col.lower():
                    print(f"⚠️  {col} found as '{df_col}' - will need mapping")
                    found = True
                    break
            if not found:
                print(f"❌ {col} - MISSING!")
    
    print("\n" + "=" * 60)
    print("RECOMMENDATION:")
    
    if date_col and date_col != 'Date':
        print(f"\n1. Rename '{date_col}' to 'Date' in your CSV")
        print("   OR")
        print("2. Use the flexible data loader (provided below)")
    
    return True


def generate_sample_data():
    """Generate sample data for development"""
    import numpy as np
    from datetime import datetime, timedelta
    
    print("\n🏗️  Generating sample data...")
    
    # Parameters
    tickers = ['JKH.N0000', 'COMB.N0000', 'HNB.N0000', 'SAMP.N0000', 'DIAL.N0000']
    start_date = datetime(2007, 1, 1)
    end_date = datetime(2024, 12, 31)
    
    all_data = []
    
    for i, ticker in enumerate(tickers):
        company_id = f"C{i+1:04d}"
        base_price = np.random.uniform(50, 500)
        
        current_date = start_date
        current_price = base_price
        
        while current_date <= end_date:
            # Skip weekends
            if current_date.weekday() < 5:
                # Random walk
                daily_return = np.random.normal(0.0002, 0.02)
                current_price *= (1 + daily_return)
                
                # OHLC
                open_price = current_price * np.random.uniform(0.98, 1.02)
                high_price = max(open_price, current_price) * np.random.uniform(1.0, 1.03)
                low_price = min(open_price, current_price) * np.random.uniform(0.97, 1.0)
                close_price = current_price
                
                # Volume
                volume = int(np.random.uniform(10000, 1000000))
                turnover = volume * close_price
                
                all_data.append({
                    'CompanyID': company_id,
                    'Ticker': ticker,
                    'Date': current_date.strftime('%Y-%m-%d'),
                    'Open': round(open_price, 2),
                    'High': round(high_price, 2),
                    'Low': round(low_price, 2),
                    'Close': round(close_price, 2),
                    'TradeVolume': int(volume / 100),
                    'ShareVolume': volume,
                    'Turnover': round(turnover, 2)
                })
            
            current_date += timedelta(days=1)
    
    # Create DataFrame and save
    df = pd.DataFrame(all_data)
    
    output_dir = 'data/raw'
    os.makedirs(output_dir, exist_ok=True)
    output_file = os.path.join(output_dir, 'cse_data_2007_2024.csv')
    
    df.to_csv(output_file, index=False)
    
    print(f"\n✅ Sample data generated!")
    print(f"   Location: {output_file}")
    print(f"   Rows: {len(df):,}")
    print(f"   Tickers: {len(tickers)}")
    print(f"   Date range: {df['Date'].min()} to {df['Date'].max()}")
    print("\n⚠️  This is SAMPLE data for development only!")
    print("   For real research, use actual CSE data.")


if __name__ == '__main__':
    filepath = 'data/raw/cse_data_2007_2024.csv'
    inspect_csv(filepath)