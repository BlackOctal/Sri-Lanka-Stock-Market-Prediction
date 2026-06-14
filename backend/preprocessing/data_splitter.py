"""
Data Splitter
=============
Handles all train / validation / test splitting for the CSE stock
prediction pipeline.

Corrections made vs original (supervisor requirements)
-------------------------------------------------------
FIX — prepare_features_target() now properly drops rows where
      rolling_vol or Market_Regime is NaN before ML training.

Supervisor requirement (from document):
  "Before training: Remove rows with NA in Rolling_Volatility and
   Market_Regime. So training dataset starts from Day 20."
  "If you fill early rows with fake values → invalid research."

BEFORE (wrong):
  df_clean = df.dropna(subset=['target'])   # only dropped missing target
  X = X.fillna(0)                           # filled NaN rolling_vol with 0

AFTER (fixed):
  drop_cols = ['target']
  if 'rolling_vol'   in df.columns: drop_cols.append('rolling_vol')
  if 'Market_Regime' in df.columns: drop_cols.append('Market_Regime')
  df_clean = df.dropna(subset=drop_cols)    # drops early NaN rows too
  # No fillna(0) on rolling_vol or Market_Regime
"""

import pandas as pd
from typing import Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)


class DataSplitter:
    """Split time series data for static and adaptive training."""

    def __init__(self, config):
        self.config = config

    # ─────────────────────────────────────────────────────────────────────
    # Static splits
    # ─────────────────────────────────────────────────────────────────────

    def get_static_splits(
        self,
        df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Return chronological 60/20/20 train / val / test splits.
        Data is sorted by Date before splitting.
        """
        logger.info("Creating static splits...")

        min_date = df["Date"].min()
        max_date = df["Date"].max()
        logger.info(f"Data range: {min_date} to {max_date}")

        return self._auto_split(df)

    def _auto_split(
        self,
        df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split based on 60/20/20 row ratio — chronological order."""
        df = df.sort_values("Date")

        total_rows = len(df)
        train_size = int(total_rows * 0.6)
        val_size   = int(total_rows * 0.2)

        train_df = df.iloc[:train_size].copy()
        val_df   = df.iloc[train_size : train_size + val_size].copy()
        test_df  = df.iloc[train_size + val_size :].copy()

        logger.info("Auto-split (60/20/20):")
        logger.info(
            f"  Train: {len(train_df)} rows "
            f"({train_df['Date'].min()} to {train_df['Date'].max()})"
        )
        logger.info(
            f"  Val: {len(val_df)} rows "
            f"({val_df['Date'].min()} to {val_df['Date'].max()})"
        )
        logger.info(
            f"  Test: {len(test_df)} rows "
            f"({test_df['Date'].min()} to {test_df['Date'].max()})"
        )

        return train_df, val_df, test_df

    # ─────────────────────────────────────────────────────────────────────
    # Adaptive (expanding window) splits
    # ─────────────────────────────────────────────────────────────────────

    def get_adaptive_windows(self, df: pd.DataFrame) -> List[Dict]:
        """
        Build year-by-year expanding windows for adaptive training.

        For each year Y (starting from the second year in the data):
          - Train on all data up to and including year Y-1
          - Test on year Y
        """
        logger.info("Creating adaptive windows...")

        df = df.sort_values("Date")
        years = sorted(df["Date"].dt.year.unique())

        if len(years) < 3:
            logger.warning(
                "Not enough years for adaptive windows. Using static split only."
            )
            return []

        windows = []

        for i in range(1, len(years)):
            train_years = years[:i]
            test_year   = years[i]

            train_end = df[df["Date"].dt.year.isin(train_years)]["Date"].max()

            train_df = df[df["Date"] <= train_end].copy()
            test_df  = df[df["Date"].dt.year == test_year].copy()

            if len(train_df) > 100 and len(test_df) > 10:
                windows.append({
                    "train_end":  train_end.strftime("%Y-%m-%d"),
                    "test_year":  test_year,
                    "train_df":   train_df,
                    "test_df":    test_df,
                    "train_size": len(train_df),
                    "test_size":  len(test_df),
                })
                logger.info(
                    f"  Window: Train up to {train_end.strftime('%Y-%m-%d')} "
                    f"→ Test {test_year} "
                    f"({len(train_df):,} / {len(test_df):,} samples)"
                )

        return windows

    # ─────────────────────────────────────────────────────────────────────
    # Feature / target preparation — FIXED
    # ─────────────────────────────────────────────────────────────────────

    def prepare_features_target(
        self,
        df: pd.DataFrame,
        feature_cols: List[str]
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Separate features and target, dropping invalid rows.

        Supervisor requirement:
            Remove rows where rolling_vol or Market_Regime is NaN
            BEFORE training. These are the early rows (first window-1
            days per ticker) that do not have enough history to compute
            a valid rolling volatility. Using them would be invalid
            research.

        What is dropped:
            1. Rows with NaN in 'target' (no next-day price to predict)
            2. Rows with NaN in 'rolling_vol' (insufficient history)
            3. Rows with NaN in 'Market_Regime' (follows from #2)

        What is NOT done (was wrong before):
            - X.fillna(0) on rolling_vol / Market_Regime columns
              — filling NaN regime values with 0 is fake data.

        Parameters
        ----------
        df           : DataFrame that has already been through
                       feature engineering AND regime detection
        feature_cols : list of feature column names to use as X

        Returns
        -------
        X : pd.DataFrame  — features, NaN-free
        y : pd.Series     — binary target (0 = SELL, 1 = BUY)
        """
        original_len = len(df)

        # ── Build the list of columns to require non-NaN ──────────────────
        # Always require target. Also require rolling_vol and Market_Regime
        # if they exist — these mark the early-history rows the supervisor
        # says must be excluded.
        required_non_nan = ["target"]

        if "rolling_vol" in df.columns:
            required_non_nan.append("rolling_vol")

        if "Market_Regime" in df.columns:
            required_non_nan.append("Market_Regime")

        # ── Drop rows with NaN in any required column ─────────────────────
        df_clean = df.dropna(subset=required_non_nan)

        dropped = original_len - len(df_clean)
        if dropped > 0:
            logger.info(
                f"[DataSplitter] Dropped {dropped:,} rows with NaN in "
                f"{required_non_nan} (early-history rows per supervisor requirement). "
                f"Remaining: {len(df_clean):,} rows."
            )

        # ── Build X and y ─────────────────────────────────────────────────
        # Only keep feature columns that actually exist in the dataframe
        available_cols = [c for c in feature_cols if c in df_clean.columns]
        missing_cols   = [c for c in feature_cols if c not in df_clean.columns]

        if missing_cols:
            logger.warning(
                f"[DataSplitter] {len(missing_cols)} feature columns not found "
                f"in dataframe and will be skipped: {missing_cols[:5]}..."
            )

        X = df_clean[available_cols].copy()
        y = df_clean["target"].copy()

        # ── Final safety fill ─────────────────────────────────────────────
        # Only fill NaN in non-regime feature columns (e.g. edge cases in
        # technical indicators). Do NOT touch rolling_vol or Market_Regime
        # columns — those are already clean after the dropna above.
        regime_cols = {"rolling_vol", "Market_Regime",
                       "regime_Stable", "regime_Recovery", "regime_Crisis",
                       "regime_ordinal"}

        non_regime_features = [c for c in available_cols if c not in regime_cols]
        remaining_nan = X[non_regime_features].isna().sum().sum()

        if remaining_nan > 0:
            logger.warning(
                f"[DataSplitter] {remaining_nan} NaN values remain in "
                f"non-regime feature columns — filling with 0."
            )
            X[non_regime_features] = X[non_regime_features].fillna(0)

        # ── Final checks ──────────────────────────────────────────────────
        final_nan   = X.isna().sum().sum()
        final_inf   = (X == float("inf")).sum().sum() + (X == float("-inf")).sum().sum()

        if final_nan > 0 or final_inf > 0:
            logger.error(
                f"[DataSplitter] Still have {final_nan} NaN and "
                f"{final_inf} inf after cleaning — force-filling with 0."
            )
            X = X.replace([float("inf"), float("-inf")], 0).fillna(0)

        logger.info(
            f"[DataSplitter] Prepared {len(X):,} samples with "
            f"{len(available_cols)} features | "
            f"NaN: {X.isna().sum().sum()} | "
            f"Target distribution: {y.value_counts().to_dict()}"
        )

        return X, y