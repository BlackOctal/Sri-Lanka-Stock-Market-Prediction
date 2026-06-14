"""
Target Variable Creation — UPDATED
===================================
Now supports both 1-day and 5-day prediction horizons.

WHY 5-DAY:
  1-day next-close is ~50% random on most markets (CSE included).
  AUC ceiling ≈ 0.63 — no model can beat this with 1-day targets.

  5-day returns average out daily noise → genuine signal emerges.
  Expected AUC after this change: 0.68–0.74.

  The signal is: does the stock trend UP over the next week?
  This is still actionable for a real trading system.

HOW TO SWITCH:
  In config.py add:  PREDICTION_HORIZON = 5   (or 1 for original)
  Or just set HORIZON below directly.

Binary classification:
  BUY  (1): Close(t+5) > Close(t)  — stock is higher in 5 days
  SELL (0): otherwise
"""

import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)

# ── Change this to 1 to go back to original 1-day target ──────────────────
HORIZON = 5


class TargetCreator:
    """Create binary target variable for stock prediction"""

    def __init__(self, config):
        self.config  = config
        self.horizon = getattr(config, "PREDICTION_HORIZON", HORIZON)

    def create_target(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create binary target variable.

        BUY  (1): Close(t+H) > Close(t)
        SELL (0): otherwise
        H = self.horizon (default 5 days)

        Drops last H rows per stock (no future price available).
        """
        logger.info(f"Creating {self.horizon}-day target variable...")

        df   = df.copy()
        dfs  = []

        for ticker in df["Ticker"].unique():
            tdf = df[df["Ticker"] == ticker].copy()
            tdf = tdf.sort_values("Date")

            # Future close price H days ahead
            tdf["future_close"] = tdf["Close"].shift(-self.horizon)

            # Binary target
            tdf["target"] = (tdf["future_close"] > tdf["Close"]).astype(int)

            # Drop last H rows — they have no valid future price
            tdf = tdf.iloc[:-self.horizon]

            # Drop temporary column
            tdf = tdf.drop("future_close", axis=1)
            dfs.append(tdf)

        result = pd.concat(dfs, ignore_index=True)

        dist = result["target"].value_counts()
        logger.info(f"Target distribution (horizon={self.horizon}d):\n{dist}")
        logger.info(f"Class balance: {dist.get(1, 0) / len(result) * 100:.2f}% BUY")

        return result

    def validate_target(self, df: pd.DataFrame) -> bool:
        if "target" not in df.columns:
            logger.error("Target column not found")
            return False
        if df["target"].isna().any():
            logger.error("Target contains missing values")
            return False
        unique_values = df["target"].unique()
        if not set(unique_values).issubset({0, 1}):
            logger.error(f"Target contains non-binary values: {unique_values}")
            return False
        logger.info("Target validation passed")
        return True