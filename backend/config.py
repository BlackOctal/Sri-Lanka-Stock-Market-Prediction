import os
from datetime import timedelta

class Config:
    """Base configuration"""
    
    # Application
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'dev-secret-key-sri-lanka-stock-prediction'
    DEBUG = False
    TESTING = False
    
    # Paths
    BASE_DIR = os.path.abspath(os.path.dirname(__file__))
    DATA_DIR = os.path.join(BASE_DIR, 'data')
    RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
    PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
    LIVE_DATA_DIR = os.path.join(DATA_DIR, 'live')
    MODEL_DIR = os.path.join(BASE_DIR, 'models', 'trained')
    
    # Dataset
    RAW_DATA_FILE = os.path.join(RAW_DATA_DIR, 'cse_data_2007_2024.csv')
    PROCESSED_DATA_FILE = os.path.join(PROCESSED_DATA_DIR, 'features_engineered.csv')
    
    # Live Scraping
    CSE_URL = "http://www.cse.lk/pages/market-statistics/market-summary"
    CSE_BACKUP_URL = "https://www.cse.lk"
    SCRAPING_TIMEOUT = 10
    CACHE_DURATION = 60
    MAX_RETRIES = 3
    
    # Time Series Splits
    TRAIN_START = '2007-01-01'
    TRAIN_END = '2018-12-31'
    VAL_START = '2019-01-01'
    VAL_END = '2021-12-31'
    TEST_START = '2022-01-01'
    TEST_END = '2024-12-31'
    
    # Adaptive Training Windows
    ADAPTIVE_WINDOWS = [
        {'train_end': '2018-12-31', 'test_year': 2019},
        {'train_end': '2019-12-31', 'test_year': 2020},
        {'train_end': '2020-12-31', 'test_year': 2021},
        {'train_end': '2021-12-31', 'test_year': 2022},
        {'train_end': '2022-12-31', 'test_year': 2023},
        {'train_end': '2023-12-31', 'test_year': 2024},
    ]
    
    # Feature Engineering
    MA_PERIODS = [5, 10, 20]
    RSI_PERIOD = 14
    MACD_FAST = 12
    MACD_SLOW = 26
    MACD_SIGNAL = 9
    VOLATILITY_WINDOWS = [10, 20]
    LAG_PERIODS = list(range(1, 11))
    
    # Market Condition Thresholds (used by live market_condition indicator)
    VOLATILITY_STABLE = 0.40
    VOLATILITY_MODERATE = 0.75

    # ── Regime Detection (volatility-based — replaces hardcoded date ranges) ──
    # RegimeDetector uses these to compute per-ticker rolling std of returns,
    # then splits the distribution into three zones via percentile thresholds.
    #
    #   rolling_vol < q_low  percentile  →  Stable
    #   q_low ≤ rolling_vol ≤ q_high     →  Recovery
    #   rolling_vol > q_high percentile  →  Crisis
    #
    # These values match RegimeDetector's defaults — centralise them here
    # so every script reads from one place.
    REGIME_WINDOW  = 20    # rolling window in trading days
    REGIME_Q_LOW   = 0.33  # 33rd percentile  → Stable / Recovery boundary
    REGIME_Q_HIGH  = 0.66  # 66th percentile  → Recovery / Crisis boundary

    # Encoding mode passed to RegimeFeatureEngineer: 'onehot' or 'ordinal'
    # 'onehot' is recommended for tree-based models (RF, GBM).
    # 'ordinal' is fine for Logistic Regression.
    REGIME_ENCODING = 'onehot'
    
    # Model Parameters
    RANDOM_STATE = 42
    N_JOBS = -1
    
    # API
    API_PREFIX = '/api'
    API_PORT = 5001
    CORS_ORIGINS = ['http://localhost:5173', 'http://localhost:3000']
    
    # Logging
    LOG_LEVEL = 'INFO'
    LOG_FILE = os.path.join(BASE_DIR, 'logs', 'app.log')


class DevelopmentConfig(Config):
    """Development configuration"""
    DEBUG = True


class ProductionConfig(Config):
    """Production configuration"""
    DEBUG = False


config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'default': DevelopmentConfig
}