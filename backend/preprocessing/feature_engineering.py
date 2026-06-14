"""
Feature Engineering Module
===========================
Implements all required features with proper NaN and infinity handling.

Corrections made vs original (supervisor requirements)
-------------------------------------------------------
The original code had a global "clean all NaN" step that used ffill,
bfill, and fillna(0) on EVERY feature column including rolling-window
features. This is wrong because:

  Supervisor: "Keep the first 19 rows in the dataset but assign NA values
  for rolling volatility and regime labels because there is insufficient
  historical data to compute a 20-day rolling standard deviation."
  "If you fill early rows with fake values → invalid research."

FIX — The global NaN cleaning step now skips rolling-window feature
columns (volatility_10, volatility_20, daily_return, log_return,
return_lag_*). These columns are allowed to keep NaN for early rows.
All other technical indicator columns (MA, RSI, MACD etc.) still get
cleaned because they use min_periods=1 internally and their early values
are real approximations, not invalid data.

The DataSplitter.prepare_features_target() handles dropping the NaN
rows before they reach the model.
"""

import pandas as pd
import numpy as np
from typing import List
import logging

logger = logging.getLogger(__name__)


# Columns that legitimately have NaN in early rows and must NOT be
# filled with fake values. These will be cleaned by DataSplitter
# (by dropping the rows) rather than here (by filling with 0).
_ROLLING_WINDOW_COLS = {
    "daily_return",
    "log_return",
    "volatility_10",
    "volatility_20",
    "rolling_vol",       # added by RegimeDetector, not this class
    "Market_Regime",     # added by RegimeDetector, not this class
}
# Also excludes all lag columns (return_lag_1 … return_lag_10)
# because they shift daily_return which itself has NaN in early rows.


class FeatureEngineer:
    """
    Complete feature engineering for CSE stock prediction.

    Technical indicators are cleaned of NaN/inf.
    Rolling-window base features (daily_return, volatility_*,
    return_lag_*) keep NaN for early rows as the supervisor requires.
    """

    def __init__(self, config):
        self.config = config

    def engineer_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply all feature engineering steps per ticker.

        Returns
        -------
        DataFrame with all engineered features.
        Rolling-window columns (daily_return, volatility_*, return_lag_*)
        have NaN for the first window-1 rows of each ticker — this is
        correct and intentional.
        """
        logger.info("Starting feature engineering...")

        df = df.copy()
        dfs = []
        skipped = 0

        for ticker in df["Ticker"].unique():
            ticker_df = df[df["Ticker"] == ticker].copy()
            # Step 1 — always sort by date ascending (supervisor requirement)
            ticker_df = ticker_df.sort_values("Date")

            if len(ticker_df) < 30:
                logger.debug(f"Skipping {ticker} — only {len(ticker_df)} rows")
                skipped += 1
                continue

            ticker_df = self._add_return_features(ticker_df)
            ticker_df = self._add_trend_features(ticker_df)
            ticker_df = self._add_volatility_features(ticker_df)
            ticker_df = self._add_liquidity_features(ticker_df)
            ticker_df = self._add_lag_features(ticker_df)

            dfs.append(ticker_df)

        if skipped > 0:
            logger.info(f"Skipped {skipped} stocks with insufficient data")

        result = pd.concat(dfs, ignore_index=True)

        # ── Clean NaN / infinity — but ONLY for non-rolling-window cols ──
        logger.info("Cleaning NaN and infinity values (non-rolling columns)...")
        feature_cols = self.get_feature_columns(result)

        # Identify which feature columns are safe to fill
        # (rolling-window cols and lag cols are excluded — they must keep NaN)
        lag_cols = {f"return_lag_{lag}" for lag in self.config.LAG_PERIODS}
        do_not_fill = _ROLLING_WINDOW_COLS | lag_cols

        cols_to_clean   = [c for c in feature_cols if c not in do_not_fill]
        cols_keep_nan   = [c for c in feature_cols if c in do_not_fill]

        logger.info(
            f"  Columns cleaned (NaN filled): {len(cols_to_clean)}"
        )
        logger.info(
            f"  Columns keeping NaN for early rows: {len(cols_keep_nan)} "
            f"(supervisor requirement — these rows dropped before training)"
        )

        for col in cols_to_clean:
            # Replace inf with NaN first
            result[col] = result[col].replace([np.inf, -np.inf], np.nan)
            # Forward fill within each ticker group
            result[col] = result.groupby("Ticker")[col].transform(
                lambda x: x.ffill()
            )
            # Backward fill (catches any remaining NaN at the start)
            result[col] = result.groupby("Ticker")[col].transform(
                lambda x: x.bfill()
            )
            # Final fallback
            result[col] = result[col].fillna(0)

            # Cap at ±5 std to remove extreme outliers
            if result[col].std() > 0:
                mean = result[col].mean()
                std  = result[col].std()
                result[col] = result[col].clip(
                    lower=mean - 5 * std,
                    upper=mean + 5 * std
                )

        # For rolling-window cols: only replace ±inf with NaN (keep NaN as-is)
        for col in cols_keep_nan:
            if col in result.columns:
                result[col] = result[col].replace([np.inf, -np.inf], np.nan)

        # ── Final verification ────────────────────────────────────────────
        inf_count = np.isinf(result[cols_to_clean].values).sum()
        nan_count = result[cols_to_clean].isna().sum().sum()

        if inf_count > 0 or nan_count > 0:
            logger.error(
                f"Still have {inf_count} inf and {nan_count} NaN in "
                f"cleaned columns — force-filling."
            )
            result[cols_to_clean] = (
                result[cols_to_clean]
                .replace([np.inf, -np.inf], 0)
                .fillna(0)
            )
        else:
            logger.info("All non-rolling feature columns clean: 0 inf, 0 NaN")

        # Count NaN in rolling cols for transparency
        for col in cols_keep_nan:
            if col in result.columns:
                nan_n = result[col].isna().sum()
                if nan_n > 0:
                    logger.info(
                        f"  {col}: {nan_n:,} NaN rows (early history — "
                        f"will be dropped before training)"
                    )

        logger.info(
            f"Feature engineering complete. "
            f"Total features: {len(feature_cols)} | "
            f"Total samples: {len(result)}"
        )

        return result

    # ─────────────────────────────────────────────────────────────────────
    # Feature group methods
    # ─────────────────────────────────────────────────────────────────────

    def _add_return_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Return-based features.

        daily_return and log_return will have NaN on the first row of
        each ticker (no previous price). These NaN values are kept
        intentionally — the supervisor requires it.
        """
        # Simple daily return (kept for compatibility with some indicators)
        df["daily_return"] = df["Close"].pct_change()
        # Do NOT fillna(0) here — keep NaN for first row
        df["daily_return"] = df["daily_return"].replace([np.inf, -np.inf], np.nan)

        # Log return — supervisor says this is the preferred return type
        # r_t = ln(P_t / P_{t-1})
        df["log_return"] = np.log(df["Close"] / df["Close"].shift(1))
        # Do NOT fillna(0) here — keep NaN for first row
        df["log_return"] = df["log_return"].replace([np.inf, -np.inf], np.nan)

        return df

    def _add_trend_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Trend indicators: Moving Averages, RSI, MACD.
        These use min_periods=1 so they produce values from Day 1 —
        no NaN issues, safe to clean.
        """
        # Moving Averages
        for period in self.config.MA_PERIODS:
            df[f"ma_{period}"] = df["Close"].rolling(
                window=period, min_periods=1
            ).mean()
            df[f"ma_{period}_ratio"] = df["Close"] / df[f"ma_{period}"]
            df[f"ma_{period}_ratio"] = (
                df[f"ma_{period}_ratio"]
                .replace([np.inf, -np.inf], 1)
                .fillna(1)
            )

        # RSI
        df["rsi"] = self._calculate_rsi(df["Close"], self.config.RSI_PERIOD)
        df["rsi"] = df["rsi"].fillna(50).clip(0, 100)

        # MACD
        macd_data = self._calculate_macd(
            df["Close"],
            self.config.MACD_FAST,
            self.config.MACD_SLOW,
            self.config.MACD_SIGNAL,
        )
        df["macd"]        = macd_data["macd"].fillna(0).replace([np.inf, -np.inf], 0)
        df["macd_signal"] = macd_data["signal"].fillna(0).replace([np.inf, -np.inf], 0)
        df["macd_diff"]   = macd_data["diff"].fillna(0).replace([np.inf, -np.inf], 0)

        return df

    def _add_volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Volatility measures.

        volatility_10 and volatility_20 are computed from daily_return.
        Because daily_return has NaN on row 1, and the rolling window
        requires the full window, these columns will have NaN for their
        first (window) rows. This is kept intentionally.
        """
        for window in self.config.VOLATILITY_WINDOWS:
            df[f"volatility_{window}"] = df["daily_return"].rolling(
                window=window,
                min_periods=window   # FIX: require full window, same as RegimeDetector
            ).std()
            # Replace inf but keep NaN (early rows)
            df[f"volatility_{window}"] = df[f"volatility_{window}"].replace(
                [np.inf, -np.inf], np.nan
            )

        # High-Low Spread — no rolling window, safe to clean
        df["hl_spread"] = (df["High"] - df["Low"]) / df["Close"]
        df["hl_spread"] = df["hl_spread"].fillna(0).replace([np.inf, -np.inf], 0)
        df["hl_spread"] = df["hl_spread"].clip(0, 1)

        # ATR — uses min_periods=1, safe to clean
        df["atr"] = self._calculate_atr(df, period=14)
        df["atr"] = df["atr"].fillna(0).replace([np.inf, -np.inf], 0)

        return df

    def _add_liquidity_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Liquidity indicators. All use fillna(0) — safe to clean.
        """
        df["volume_change"] = df["ShareVolume"].pct_change()
        df["volume_change"] = (
            df["volume_change"].fillna(0)
            .replace([np.inf, -np.inf], 0)
            .clip(-10, 10)
        )

        df["turnover_change"] = df["Turnover"].pct_change()
        df["turnover_change"] = (
            df["turnover_change"].fillna(0)
            .replace([np.inf, -np.inf], 0)
            .clip(-10, 10)
        )

        df["vwap"] = self._calculate_vwap(df)
        df["vwap"] = df["vwap"].replace([np.inf, -np.inf], np.nan)
        df["vwap"] = df["vwap"].fillna(df["Close"])

        df["obv"] = self._calculate_obv(df)
        df["obv"] = df["obv"].fillna(0).replace([np.inf, -np.inf], 0)

        df["pvt"] = self._calculate_pvt(df)
        df["pvt"] = df["pvt"].fillna(0).replace([np.inf, -np.inf], 0)

        avg_volume = df["ShareVolume"].rolling(20, min_periods=1).mean()
        avg_volume = avg_volume.replace(0, 1)
        df["volume_ratio"] = df["ShareVolume"] / avg_volume
        df["volume_ratio"] = (
            df["volume_ratio"].fillna(1)
            .replace([np.inf, -np.inf], 1)
            .clip(0, 100)
        )

        return df

    def _add_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Lag features: lag_1 through lag_10 of daily_return.

        Because daily_return has NaN for the first row, and because we
        shift by up to 10, the first 10+ rows per ticker will have NaN
        in lag columns. These are kept intentionally — the supervisor
        says do not fill with fake values.
        """
        for lag in self.config.LAG_PERIODS:
            df[f"return_lag_{lag}"] = df["daily_return"].shift(lag)
            # Replace inf but keep NaN
            df[f"return_lag_{lag}"] = df[f"return_lag_{lag}"].replace(
                [np.inf, -np.inf], np.nan
            )

        return df

    # ─────────────────────────────────────────────────────────────────────
    # Technical indicator helpers (unchanged)
    # ─────────────────────────────────────────────────────────────────────

    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate Relative Strength Index."""
        delta = prices.diff()
        gain  = delta.where(delta > 0, 0).rolling(window=period, min_periods=1).mean()
        loss  = (-delta.where(delta < 0, 0)).rolling(window=period, min_periods=1).mean()
        loss  = loss.replace(0, 1e-10)
        rs    = gain / loss
        return 100 - (100 / (1 + rs))

    def _calculate_macd(
        self,
        prices: pd.Series,
        fast: int = 12,
        slow: int = 26,
        signal: int = 9,
    ) -> dict:
        """Calculate MACD indicator."""
        ema_fast    = prices.ewm(span=fast,   adjust=False, min_periods=1).mean()
        ema_slow    = prices.ewm(span=slow,   adjust=False, min_periods=1).mean()
        macd        = ema_fast - ema_slow
        macd_signal = macd.ewm(span=signal,   adjust=False, min_periods=1).mean()
        macd_diff   = macd - macd_signal
        return {"macd": macd, "signal": macd_signal, "diff": macd_diff}

    def _calculate_atr(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate Average True Range."""
        high_low   = df["High"] - df["Low"]
        high_close = np.abs(df["High"] - df["Close"].shift())
        low_close  = np.abs(df["Low"]  - df["Close"].shift())
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        return true_range.rolling(window=period, min_periods=1).mean()

    def _calculate_vwap(self, df: pd.DataFrame) -> pd.Series:
        """Calculate Volume Weighted Average Price."""
        typical_price = (df["High"] + df["Low"] + df["Close"]) / 3
        volume_cumsum = df["ShareVolume"].cumsum().replace(0, 1)
        return (typical_price * df["ShareVolume"]).cumsum() / volume_cumsum

    def _calculate_obv(self, df: pd.DataFrame) -> pd.Series:
        """Calculate On-Balance Volume."""
        obv = np.where(
            df["Close"] > df["Close"].shift(1),
            df["ShareVolume"],
            np.where(df["Close"] < df["Close"].shift(1), -df["ShareVolume"], 0),
        )
        return pd.Series(obv, index=df.index).cumsum()

    def _calculate_pvt(self, df: pd.DataFrame) -> pd.Series:
        """Calculate Price Volume Trend."""
        price_change = (
            df["Close"].pct_change().fillna(0).replace([np.inf, -np.inf], 0)
        )
        return (price_change * df["ShareVolume"]).cumsum()

    # ─────────────────────────────────────────────────────────────────────
    # Column list helper
    # ─────────────────────────────────────────────────────────────────────

    def get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """
        Return feature column names (excludes metadata and target columns).
        """
        exclude_cols = {
            "CompanyID", "Ticker", "Date",
            "Open", "High", "Low", "Close",
            "TradeVolume", "ShareVolume", "Turnover",
            "target",
            # Regime columns are added by RegimeDetector, not this class
            "rolling_vol", "Market_Regime",
        }
        return [col for col in df.columns if col not in exclude_cols]