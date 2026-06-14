"""
Regime Classifier
==================
Determines the LIVE / CURRENT market regime for the dashboard display.

Fixes in this version
----------------------
FIX 1 — _regime_from_volatility() was producing 93%+ annualised vol
  CAUSE: The old code did:
      recent = df.sort_values("Date").tail(30 * num_tickers)
  This mixes all tickers in a global tail — their cross-ticker price
  level differences inflate the std() to impossible values like 93%.

  FIX: groupby("Ticker").tail(60) → compute std PER ticker → MEDIAN.

FIX 2 — Regime always "Crisis" because inflated vol > MODERATE threshold.
  FIX: Correct per-ticker calculation removes the inflation.

FIX 3 — Sanity filter: skip any ticker whose annualised vol > 300%
  (these are data errors — penny stocks with sporadic trade records).
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional
from datetime import datetime
import os
import logging

logger = logging.getLogger(__name__)


class RegimeClassifier:

    def __init__(self, config):
        self.config = config
        self.regime_definitions = {}   # no hardcoded date ranges

    def classify_regime(self, date) -> str:
        return "Recovery"

    def add_regime_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if "Market_Regime" in df.columns:
            df["regime"] = df["Market_Regime"]
        else:
            df["regime"] = "Recovery"
        return df

    def get_regime_statistics(self, df: pd.DataFrame) -> Dict:
        stats = {}
        for regime_name in ["Stable", "Recovery", "Crisis"]:
            regime_df = df[df.get("Market_Regime", pd.Series()) == regime_name] if "Market_Regime" in df.columns else df.iloc[0:0]
            if len(regime_df) == 0:
                continue
            if "daily_return" not in regime_df.columns:
                regime_df = regime_df.copy()
                regime_df["daily_return"] = regime_df["Close"].pct_change()
            ret = regime_df["daily_return"].replace([np.inf, -np.inf], np.nan).dropna()
            stats[regime_name] = {
                "num_observations": len(regime_df),
                "avg_return":  float(ret.mean()) if len(ret) else 0,
                "volatility":  float(ret.std())  if len(ret) else 0,
                "min_return":  float(ret.min())  if len(ret) else 0,
                "max_return":  float(ret.max())  if len(ret) else 0,
                "characteristics": f"{regime_name} market period",
            }
        return stats

    def get_current_regime(self) -> Dict:
        vol_regime = self._regime_from_volatility()
        if vol_regime:
            return vol_regime
        return self._calendar_estimate()

    def _regime_from_volatility(self) -> Optional[Dict]:
        """
        Compute current regime from recent per-ticker volatility.

        Steps:
        1. Get last 60 rows PER TICKER (groupby tail, not global tail)
        2. Compute log return for each ticker: ln(P_t / P_{t-1})
        3. Filter out daily returns > 50% (data errors)
        4. Annualise: daily_std * sqrt(252)
        5. Skip tickers with annual vol > 300% (bad data)
        6. Take MEDIAN across valid tickers
        7. Classify against thresholds
        """
        try:
            pf = os.path.join(self.config.PROCESSED_DATA_DIR, "features_engineered.csv")
            if not os.path.exists(pf):
                return None

            df = pd.read_csv(pf, parse_dates=["Date"])
            if df.empty or "Ticker" not in df.columns:
                return None

            # Per-ticker last 60 rows
            recent = (
                df.sort_values("Date")
                .groupby("Ticker", group_keys=False)
                .tail(60)
            )

            ticker_vols = []

            for ticker, grp in recent.groupby("Ticker"):
                grp = grp.sort_values("Date")

                # Prefer log_return, fall back to computing from Close
                if "log_return" in grp.columns:
                    ret = grp["log_return"].replace([np.inf, -np.inf], np.nan).dropna()
                elif "Close" in grp.columns:
                    close = grp["Close"].replace([np.inf, -np.inf], np.nan).dropna()
                    if len(close) < 2:
                        continue
                    ret = np.log(close / close.shift(1)).dropna()
                else:
                    continue

                # Remove outlier returns (> ±50% in a day = data error)
                ret = ret[ret.abs() < 0.50]

                if len(ret) < 10:
                    continue

                annual_vol = float(ret.std()) * (252 ** 0.5)

                # Sanity: > 300% annual vol is a data error
                if annual_vol > 3.0:
                    continue

                ticker_vols.append(annual_vol)

            if not ticker_vols:
                return None

            median_vol = float(np.median(ticker_vols))

            stable_t   = getattr(self.config, "VOLATILITY_STABLE",  0.40)
            moderate_t = getattr(self.config, "VOLATILITY_MODERATE", 0.75)

            if median_vol < stable_t:
                regime = "Stable"
                char   = f"Low volatility ({median_vol*100:.1f}% annualised) — market is stable"
            elif median_vol < moderate_t:
                regime = "Recovery"
                char   = f"Moderate volatility ({median_vol*100:.1f}% annualised) — transitional phase"
            else:
                regime = "Crisis"
                char   = f"High volatility ({median_vol*100:.1f}% annualised) — elevated risk"

            now = datetime.now()
            return {
                "regime":          regime,
                "characteristics": char,
                "annual_vol_pct":  round(median_vol * 100, 2),
                "tickers_used":    len(ticker_vols),
                "start_date":      now.strftime("%Y-%m-01"),
                "end_date":        now.strftime("%Y-%m-%d"),
                "source":          "volatility_computed",
            }

        except Exception as e:
            logger.debug(f"_regime_from_volatility: {e}")
            return None

    def _calendar_estimate(self) -> Dict:
        now  = datetime.now()
        year = now.year
        if year >= 2025:
            regime, char = "Recovery", "Post-2024 Sri Lanka market recovery"
        elif year >= 2022:
            regime, char = "Crisis",   "Economic crisis period 2022-2024"
        else:
            regime, char = "Stable",   "Pre-crisis stable market"
        return {
            "regime": regime, "characteristics": char,
            "annual_vol_pct": None, "tickers_used": 0,
            "start_date": f"{year}-01-01",
            "end_date": now.strftime("%Y-%m-%d"),
            "source": "calendar_estimate",
            "note": "Run train_all_models.py for data-driven regime detection.",
        }