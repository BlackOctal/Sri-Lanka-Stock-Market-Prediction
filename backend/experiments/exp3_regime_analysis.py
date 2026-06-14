"""
Experiment 3: Market Regime Analysis
=====================================
Analyses model performance across three market regimes — Stable, Recovery,
and Crisis — that are determined **mathematically** from rolling volatility,
NOT by hardcoded date ranges.

How regimes are assigned
------------------------
1.  Per-ticker daily log-returns are computed from the Close price.
2.  A rolling std over REGIME_WINDOW trading days gives a volatility value
    for every row.
3.  Thresholds are fitted on TRAINING data only (no look-ahead leakage):
      - below 33rd percentile  →  Stable
      - 33rd – 66th percentile →  Recovery
      - above 66th percentile  →  Crisis
4.  Those thresholds are then applied to the full dataset.

This replaces the previous approach of manually assigning date windows
(e.g. "2022 = Crisis") with a data-driven classification.
"""

import pandas as pd
import numpy as np
from typing import Dict
import logging

from evaluation.metrics import MetricsCalculator
from regime.regime_detector import RegimeDetector

logger = logging.getLogger(__name__)


class Experiment3:
    """Experiment 3: Volatility-based regime analysis."""

    def __init__(self, config):
        self.config = config
        self.metrics_calc = MetricsCalculator()

        # Build RegimeDetector from config values so thresholds are
        # consistent with the rest of the pipeline.
        self.detector = RegimeDetector(
            window=getattr(config, 'REGIME_WINDOW', 20),
            q_low=getattr(config,  'REGIME_Q_LOW',  0.33),
            q_high=getattr(config, 'REGIME_Q_HIGH', 0.66),
        )

    # ─────────────────────────────────────────────────────────────────────
    # Public entry point
    # ─────────────────────────────────────────────────────────────────────

    def run(
        self,
        model,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        feature_cols: list,
    ) -> Dict:
        """
        Analyse model performance per volatility-based regime.

        Parameters
        ----------
        model        : a trained sklearn-compatible model
        train_df     : training split (used ONLY to fit regime thresholds)
        test_df      : test split (evaluated here)
        feature_cols : list of feature column names

        Returns
        -------
        dict with keys: regime_results, comparison, conclusion,
                        detector_summary
        """
        logger.info("Running Experiment 3: Volatility-based Regime Analysis")

        # ── Step 1: fit thresholds on training data, label both splits ───
        logger.info("  Fitting regime thresholds on training data...")
        self.detector.fit(train_df)
        summary = self.detector.summary()
        logger.info(
            f"  Thresholds → Stable < {summary['thresh_stable_below']} | "
            f"Crisis > {summary['thresh_crisis_above']}"
        )

        test_df = self.detector.transform(test_df)

        regime_counts = test_df['Market_Regime'].value_counts()
        logger.info(f"  Regime distribution in test set:\n{regime_counts.to_string()}")

        # ── Step 2: evaluate model per regime ────────────────────────────
        results = {}

        for regime_name in ['Stable', 'Recovery', 'Crisis']:
            regime_df = test_df[test_df['Market_Regime'] == regime_name].copy()

            if len(regime_df) == 0:
                logger.warning(f"  No test rows labelled '{regime_name}' — skipping")
                continue

            logger.info(
                f"  Evaluating on '{regime_name}' regime "
                f"({len(regime_df)} rows) ..."
            )

            # Only keep feature columns present in this subset
            available_cols = [c for c in feature_cols if c in regime_df.columns]
            X_regime = regime_df[available_cols].replace(
                [np.inf, -np.inf], np.nan
            ).fillna(0)
            y_true = regime_df['target'].values

            # Support both static and adaptive models
            if hasattr(model, 'predict_for_year'):
                y_pred, y_proba = self._predict_adaptive(model, regime_df, available_cols)
            else:
                y_pred  = model.predict(X_regime)
                y_proba = model.predict_proba(X_regime)

            metrics = self.metrics_calc.calculate_all_metrics(
                y_true, y_pred, y_proba
            )

            # Compute the actual rolling volatility stats for this regime
            avg_vol = float(regime_df['rolling_vol'].mean()) \
                if 'rolling_vol' in regime_df.columns \
                else float(regime_df.groupby('Ticker')['daily_return'].std().mean()
                           if 'daily_return' in regime_df.columns else np.nan)

            # Record the date range that happened to fall into this regime
            date_min = regime_df['Date'].min()
            date_max = regime_df['Date'].max()

            results[regime_name] = {
                'metrics':        metrics,
                'num_samples':    len(regime_df),
                'date_range':     f"{date_min.date()} to {date_max.date()}",
                'description':    (
                    f"Volatility-based '{regime_name}' regime "
                    f"(thresh_stable<{summary['thresh_stable_below']:.5f}, "
                    f"thresh_crisis>{summary['thresh_crisis_above']:.5f})"
                ),
                'avg_volatility': avg_vol,
            }

        # ── Step 3: summarise ─────────────────────────────────────────────
        comparison = self._compare_regimes(results)

        return {
            'regime_results':   results,
            'comparison':       comparison,
            'conclusion':       self._generate_conclusion(results),
            'detector_summary': summary,
        }

    # ─────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ─────────────────────────────────────────────────────────────────────

    def _predict_adaptive(self, model, regime_df, feature_cols):
        """Dispatch to adaptive model's per-year predict methods."""
        all_preds, all_proba = [], []
        years = sorted(regime_df['Date'].dt.year.unique())

        for year in years:
            year_data = regime_df[regime_df['Date'].dt.year == year]
            X_year = year_data[feature_cols].replace(
                [np.inf, -np.inf], np.nan
            ).fillna(0)

            preds = model.predict_for_year(X_year, year)
            proba = model.predict_proba_for_year(X_year, year)

            all_preds.extend(preds)
            all_proba.extend(proba)

        return np.array(all_preds), np.array(all_proba)

    def _compare_regimes(self, results: Dict) -> pd.DataFrame:
        """Build a flat comparison DataFrame from per-regime results."""
        rows = []
        for regime_name, regime_data in results.items():
            m = regime_data['metrics']
            rows.append({
                'regime':        regime_name,
                'accuracy':      m['accuracy'],
                'precision':     m['precision'],
                'recall':        m['recall'],
                'f1_score':      m['f1_score'],
                'auc_roc':       m.get('auc_roc'),
                'samples':       regime_data['num_samples'],
                'avg_volatility': regime_data['avg_volatility'],
                'date_range':    regime_data['date_range'],
            })
        return pd.DataFrame(rows)

    def _generate_conclusion(self, results: Dict) -> str:
        """Generate a plain-language conclusion from per-regime F1 scores."""
        if not results:
            return "No regime results available."

        f1_scores = {
            r: d['metrics']['f1_score']
            for r, d in results.items()
        }

        best_regime  = max(f1_scores, key=f1_scores.get)
        worst_regime = min(f1_scores, key=f1_scores.get)

        conclusion = (
            f"Model performs best during the '{best_regime}' regime "
            f"(F1: {f1_scores[best_regime]:.3f}) and worst during "
            f"'{worst_regime}' (F1: {f1_scores[worst_regime]:.3f}). "
        )

        if 'Crisis' in results and 'Stable' in results:
            crisis_f1 = results['Crisis']['metrics']['f1_score']
            stable_f1 = results['Stable']['metrics']['f1_score']

            if stable_f1 > 0 and crisis_f1 < stable_f1 * 0.90:
                conclusion += (
                    "Significant performance degradation during high-volatility "
                    "(Crisis) periods suggests the model struggles when market "
                    "conditions deviate strongly from the training distribution."
                )
            else:
                conclusion += (
                    "The model maintains broadly consistent performance across "
                    "Stable, Recovery, and Crisis regimes, indicating reasonable "
                    "robustness to changing volatility conditions."
                )

        return conclusion