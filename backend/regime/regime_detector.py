"""
Regime Detector
===============
Assigns a Market_Regime label (Stable / Recovery / Crisis) to every row
using **volatility-based quantile thresholds** computed from the training
window only.

Why quantiles?
- Avoids hard-coding absolute thresholds that may be meaningless for a
  different dataset or market.
- Labels are determined by *relative* volatility so roughly 1/3 of
  observations fall into each bucket.

How it works (supervisor-corrected version):
1. Sort each ticker's rows by Date in ascending order.
2. Compute per-ticker LOG returns:  r_t = ln(P_t / P_{t-1})
   (log returns are more standard in finance than simple pct_change)
3. Compute 20-day rolling std of those log returns.
   min_periods = window (20) so the first valid value only appears at
   Day 20 — Days 1-19 remain NaN. This is correct per supervisor.
4. Pool all NON-NaN rolling-vol values from the *training set* to find
   the 33rd and 66th percentile thresholds.
5. Apply those thresholds to the full dataset (train + test) — no leakage.
   Rows whose rolling_vol is still NaN (early rows) keep Market_Regime = NaN.

Corrections made vs original code
-----------------------------------
FIX 1 — Return type:
  BEFORE: daily_ret = grp_sorted["Close"].pct_change()       (simple return)
  AFTER:  log_ret   = np.log(grp_sorted["Close"] /
                             grp_sorted["Close"].shift(1))   (log return)
  Reason: supervisor document explicitly says to use log returns.

FIX 2 — min_periods:
  BEFORE: min_periods=max(5, self.window // 4)  → first value at Day 5
  AFTER:  min_periods=self.window               → first value at Day 20
  Reason: supervisor says "keep first 19 rows as NaN — filling early rows
  with fake values = invalid research".

FIX 3 — NaN classification fallback:
  BEFORE: if pd.isna(vol): return "Recovery"   (fills NaN with fake label)
  AFTER:  if pd.isna(vol): return np.nan        (keeps NaN as NaN)
  Reason: supervisor says early rows must have NaN in Market_Regime.

Usage:
    detector = RegimeDetector(window=20)
    detector.fit(train_df)             # learns thresholds from training data
    df_labelled = detector.transform(df)    # adds 'Market_Regime' column
    print(detector.summary())              # inspect thresholds
"""

import pandas as pd
import numpy as np
import logging
from typing import Optional, Dict

logger = logging.getLogger(__name__)


class RegimeDetector:
    """
    Volatility-quantile based market regime labeler.

    Supervisor-required behaviour:
    - Uses log returns (not simple pct_change)
    - Requires full window (min_periods = window) so early rows stay NaN
    - Keeps Market_Regime as NaN for rows with insufficient history
    """

    LABELS = ("Stable", "Recovery", "Crisis")

    def __init__(self, window: int = 20, q_low: float = 0.33, q_high: float = 0.66):
        """
        Parameters
        ----------
        window  : rolling window in trading days (default 20 = ~1 month)
                  The first valid rolling_vol appears at row = window.
                  Rows before that keep NaN (supervisor requirement).
        q_low   : lower quantile — below this is Stable   (default 0.33)
        q_high  : upper quantile — above this is Crisis   (default 0.66)
        """
        self.window  = window
        self.q_low   = q_low
        self.q_high  = q_high

        # Set by .fit()
        self.thresh_low:  Optional[float] = None
        self.thresh_high: Optional[float] = None
        self._is_fitted = False

    # ─────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────

    def fit(self, train_df: pd.DataFrame) -> "RegimeDetector":
        """
        Learn volatility thresholds from the TRAINING set only.

        IMPORTANT: Always call fit() on training data only to avoid
        data leakage — thresholds must not be influenced by test data.

        Parameters
        ----------
        train_df : DataFrame with at minimum ['Ticker', 'Date', 'Close']
        """
        vol_series = self._compute_rolling_vol(train_df)

        # Drop NaN — early rows (first window-1 days per ticker) are
        # correctly NaN and must be excluded from threshold computation.
        vol_clean = vol_series.replace([np.inf, -np.inf], np.nan).dropna()

        if len(vol_clean) < 10:
            raise ValueError(
                "Not enough volatility observations to compute thresholds. "
                "Need at least 10 rows after rolling-window calculation."
            )

        # 33rd and 66th percentile thresholds from training data
        self.thresh_low  = float(np.quantile(vol_clean, self.q_low))
        self.thresh_high = float(np.quantile(vol_clean, self.q_high))
        self._is_fitted  = True

        logger.info(
            f"[RegimeDetector] Fitted on {len(vol_clean):,} vol observations | "
            f"window={self.window}d | "
            f"Stable < {self.thresh_low:.6f} | "
            f"Crisis > {self.thresh_high:.6f}"
        )
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add 'rolling_vol' and 'Market_Regime' columns to df.

        Rows with insufficient history (first window-1 rows per ticker)
        will have rolling_vol = NaN and Market_Regime = NaN.
        These rows should be excluded from ML training — see DataSplitter.

        Parameters
        ----------
        df : DataFrame with at minimum ['Ticker', 'Date', 'Close']

        Returns
        -------
        Copy of df with two new columns appended.
        """
        if not self._is_fitted:
            raise RuntimeError(
                "RegimeDetector is not fitted. Call .fit(train_df) first."
            )

        df = df.copy()
        df["rolling_vol"]   = self._compute_rolling_vol(df)

        # _classify returns NaN for early rows — this is intentional
        df["Market_Regime"] = df["rolling_vol"].apply(self._classify)

        # Log distribution (NaN rows excluded from count)
        valid = df["Market_Regime"].dropna()
        nan_count = df["Market_Regime"].isna().sum()
        counts = valid.value_counts()
        logger.info(
            f"[RegimeDetector] Regime distribution (valid rows only):\n"
            f"{counts.to_string()}\n"
            f"  NaN rows (early history, excluded from training): {nan_count:,}"
        )
        return df

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """
        Convenience: fit on train_df then transform it.
        Use only on training data.
        """
        return self.fit(train_df).transform(train_df)

    def summary(self) -> Dict:
        """Return a human-readable summary of the fitted thresholds."""
        if not self._is_fitted:
            return {"fitted": False}
        return {
            "fitted":              True,
            "window_days":         self.window,
            "return_type":         "log_return",
            "min_periods":         self.window,
            "q_low":               self.q_low,
            "q_high":              self.q_high,
            "thresh_stable_below": round(self.thresh_low,  6),
            "thresh_crisis_above": round(self.thresh_high, 6),
            "label_map": {
                f"vol < {self.thresh_low:.6f}":                            "Stable",
                f"{self.thresh_low:.6f} <= vol <= {self.thresh_high:.6f}": "Recovery",
                f"vol > {self.thresh_high:.6f}":                           "Crisis",
                "vol = NaN (first window-1 rows)":                         "NaN — excluded from training",
            },
        }

    # ─────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ─────────────────────────────────────────────────────────────────────

    def _compute_rolling_vol(self, df: pd.DataFrame) -> pd.Series:
        """
        Per-ticker 20-day rolling std of LOG returns, aligned to df.index.

        Supervisor requirements implemented here:
        1. Sort by Date ascending before computing returns.
        2. Use log return: r_t = ln(P_t / P_{t-1})
           NOT simple pct_change (P_t - P_{t-1}) / P_{t-1}
        3. min_periods = self.window so the first valid value only
           appears at Day 20. Days 1-19 remain NaN per each ticker.
        """
        result = pd.Series(np.nan, index=df.index, dtype=float)

        for ticker, grp in df.groupby("Ticker"):
            # Step 1 — sort by date ascending (supervisor requirement)
            grp_sorted = grp.sort_values("Date")

            # Step 2 — compute LOG returns (supervisor requirement)
            # r_t = ln(P_t / P_{t-1})
            # Using shift(1) to get P_{t-1}. First row = NaN (no previous price).
            log_ret = np.log(
                grp_sorted["Close"] / grp_sorted["Close"].shift(1)
            )
            # Replace any ±inf (e.g. from zero prices) with NaN — do not fill
            log_ret = log_ret.replace([np.inf, -np.inf], np.nan)

            # Step 3 — rolling std with min_periods = full window
            # This means the first valid rolling_vol appears at row index
            # = window (Day 20 for window=20).
            # Days 1 through window-1 remain NaN — this is correct.
            # BEFORE (wrong): min_periods=max(5, self.window // 4) → Day 5
            # AFTER  (fixed): min_periods=self.window              → Day 20
            rolling_vol = log_ret.rolling(
                window=self.window,
                min_periods=self.window   # FIX: require full window
            ).std()

            result.loc[rolling_vol.index] = rolling_vol.values

        return result

    def _classify(self, vol) -> object:
        """
        Map a single rolling_vol scalar to a regime label.

        Supervisor requirement: NaN rows (early history rows) must
        keep NaN as their label — do NOT assign a fake label like
        'Recovery'. The NaN rows will be removed in DataSplitter
        before ML training.

        BEFORE (wrong): if pd.isna(vol): return "Recovery"
        AFTER  (fixed): if pd.isna(vol): return np.nan
        """
        # FIX: return NaN instead of fake "Recovery" label
        if pd.isna(vol) or np.isinf(vol):
            return np.nan

        if vol < self.thresh_low:
            return "Stable"
        if vol > self.thresh_high:
            return "Crisis"
        return "Recovery"