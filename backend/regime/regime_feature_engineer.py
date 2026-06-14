"""
Regime Feature Engineer
=======================
Takes a DataFrame that already has a 'Market_Regime' column (added by
RegimeDetector) and appends the appropriate numeric/encoded features so
your existing ML models can consume regime information.

Two encoding modes are supported:

  1. One-hot (default)
     Adds: regime_Stable, regime_Recovery, regime_Crisis  (all 0/1)
     Best for tree-based models (RF, GBM) — no ordering assumption.

  2. Ordinal
     Maps Stable=0, Recovery=1, Crisis=2  → single 'regime_ordinal' column.
     Best for logistic regression (interpretable coefficient).

The class also exposes:
  - get_regime_feature_cols()  → list of columns it added
  - regime_stats(df)           → class-balance stats per regime

NOTE: This class does NOT modify the raw feature list you already have.
It only *appends* regime columns so your existing pipeline stays intact.

Usage:
    rfe = RegimeFeatureEngineer(mode="onehot")
    df_with_regime_features = rfe.add_regime_features(df)
    regime_cols = rfe.get_regime_feature_cols()
    all_feature_cols = existing_feature_cols + regime_cols
"""

import pandas as pd
import numpy as np
import logging
from typing import List

logger = logging.getLogger(__name__)

# Canonical regime order (must match RegimeDetector.LABELS)
REGIME_ORDER = ["Stable", "Recovery", "Crisis"]


class RegimeFeatureEngineer:
    """Encodes 'Market_Regime' as ML-ready numeric features."""

    def __init__(self, mode: str = "onehot"):
        """
        Parameters
        ----------
        mode : 'onehot' (default) or 'ordinal'
        """
        if mode not in ("onehot", "ordinal"):
            raise ValueError("mode must be 'onehot' or 'ordinal'")
        self.mode = mode
        self._regime_cols: List[str] = []

    # ─────────────────────────────────────────────────────────────────────

    def add_regime_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Encode 'Market_Regime' and append encoded columns to df.

        Parameters
        ----------
        df : DataFrame that contains 'Market_Regime' (string column).

        Returns
        -------
        df copy with new regime feature columns appended.
        """
        if "Market_Regime" not in df.columns:
            raise ValueError(
                "'Market_Regime' column not found. "
                "Run RegimeDetector.transform() on df first."
            )

        df = df.copy()

        if self.mode == "onehot":
            df = self._add_onehot(df)
        else:
            df = self._add_ordinal(df)

        logger.info(
            f"[RegimeFeatureEngineer] Added {len(self._regime_cols)} regime feature(s) "
            f"using '{self.mode}' encoding: {self._regime_cols}"
        )
        return df

    def get_regime_feature_cols(self) -> List[str]:
        """
        Return the list of column names this class added.
        Call after add_regime_features().
        """
        if not self._regime_cols:
            logger.warning(
                "No regime features generated yet. "
                "Call add_regime_features() first."
            )
        return self._regime_cols.copy()

    def regime_stats(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Return a DataFrame showing the label distribution and BUY-rate
        per regime (useful for sanity-checking).

        Parameters
        ----------
        df : DataFrame with 'Market_Regime' and optionally 'target'.
        """
        if "Market_Regime" not in df.columns:
            raise ValueError("Need 'Market_Regime' column.")

        rows = []
        for regime in REGIME_ORDER:
            sub = df[df["Market_Regime"] == regime]
            row = {
                "Regime":   regime,
                "Count":    len(sub),
                "Pct_rows": round(len(sub) / max(len(df), 1) * 100, 2),
            }
            if "target" in df.columns:
                row["BUY_rate"] = round(sub["target"].mean() * 100, 2) if len(sub) > 0 else None
            rows.append(row)
        return pd.DataFrame(rows)

    # ─────────────────────────────────────────────────────────────────────
    # Internal encoders
    # ─────────────────────────────────────────────────────────────────────

    def _add_onehot(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add one binary column per regime: regime_Stable, regime_Recovery, regime_Crisis."""
        for label in REGIME_ORDER:
            col = f"regime_{label}"
            df[col] = (df["Market_Regime"] == label).astype(int)

        self._regime_cols = [f"regime_{r}" for r in REGIME_ORDER]
        return df

    def _add_ordinal(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add a single ordinal column: 0=Stable, 1=Recovery, 2=Crisis."""
        ordinal_map = {label: idx for idx, label in enumerate(REGIME_ORDER)}
        df["regime_ordinal"] = df["Market_Regime"].map(ordinal_map).fillna(1).astype(int)
        self._regime_cols = ["regime_ordinal"]
        return df