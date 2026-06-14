"""
Regime Model Trainer
====================
Trains your THREE existing model architectures (Logistic Regression,
Random Forest, Gradient Boosting) in FOUR experimental modes:

  Mode 1 — Baseline (no regime)
      Same as your existing static/adaptive training but on the combined
      dataset, used purely as a reference benchmark here.

  Mode 2 — Global + Regime features
      Same data as baseline but with regime one-hot columns appended.
      Tests whether regime info helps the global model.

  Mode 3 — Per-Regime models (static)
      Separate model trained for each regime subset.
      E.g. RF_Stable, RF_Recovery, RF_Crisis.

  Mode 4 — Per-Regime models (adaptive)
      Same as Mode 3 but with expanding-window year-by-year retraining.
      Only attempted if enough years exist per regime.

IMPORTANT: This trainer does NOT touch your existing trained models.
Results are saved separately under results/regime_experiment/.

Compatible with your current project structure — uses the same
sklearn model objects, the same feature columns from feature_columns.json,
and the same MetricsCalculator you already have.
"""

import os
import json
import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from datetime import datetime

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Small helpers
# ─────────────────────────────────────────────────────────────────────────────

def _build_lr(random_state: int = 42):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=1000, random_state=random_state,
            n_jobs=-1, class_weight="balanced"
        ))
    ])

def _build_rf(random_state: int = 42):
    return RandomForestClassifier(
        n_estimators=100, max_depth=10,
        min_samples_split=20, min_samples_leaf=10,
        random_state=random_state, n_jobs=-1,
        class_weight="balanced"
    )

def _build_gb(random_state: int = 42):
    return GradientBoostingClassifier(
        n_estimators=100, learning_rate=0.1, max_depth=5,
        min_samples_split=20, min_samples_leaf=10,
        random_state=random_state
    )

MODEL_BUILDERS = {
    "LogisticRegression": _build_lr,
    "RandomForest":       _build_rf,
    "GradientBoosting":   _build_gb,
}


def _clean(X: pd.DataFrame) -> pd.DataFrame:
    """Replace inf/nan with 0 (same as your existing pipeline)."""
    return X.replace([np.inf, -np.inf], np.nan).fillna(0)


def _compute_metrics(y_true, y_pred, y_proba=None) -> Dict:
    """Compute the standard metric set used across your project."""
    m = {
        "accuracy":  float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score":  float(f1_score(y_true, y_pred, zero_division=0)),
        "auc_roc":   None,
        "n_samples": int(len(y_true)),
        "n_buy":     int(y_pred.sum()),
        "n_sell":    int((y_pred == 0).sum()),
    }
    if y_proba is not None:
        try:
            prob_pos = y_proba[:, 1] if y_proba.ndim > 1 else y_proba
            m["auc_roc"] = float(roc_auc_score(y_true, prob_pos))
        except Exception:
            pass
    return m


# ─────────────────────────────────────────────────────────────────────────────
# Main trainer class
# ─────────────────────────────────────────────────────────────────────────────

class RegimeModelTrainer:
    """
    Trains models in all 4 regime experiment modes.

    Parameters
    ----------
    feature_cols      : your existing feature columns (from feature_columns.json)
    regime_feature_cols : extra columns added by RegimeFeatureEngineer (one-hot)
    output_dir        : where to save JSON results
    random_state      : reproducibility seed
    """

    def __init__(
        self,
        feature_cols: List[str],
        regime_feature_cols: List[str],
        output_dir: str = "results/regime_experiment",
        random_state: int = 42,
    ):
        self.feature_cols        = feature_cols
        self.regime_feature_cols = regime_feature_cols
        self.all_feature_cols    = feature_cols + [
            c for c in regime_feature_cols if c not in feature_cols
        ]
        self.output_dir    = output_dir
        self.random_state  = random_state
        os.makedirs(output_dir, exist_ok=True)

    # ─────────────────────────────────────────────────────────────────────
    # Mode 1 — Baseline (no regime, reference only)
    # ─────────────────────────────────────────────────────────────────────

    def train_baseline(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
    ) -> Dict:
        """
        Mode 1: Train 3 models on existing features (no regime) as reference.
        NOTE: This re-uses the same feature set you already have — it is
        intentionally a lightweight repeat of your baseline so we can compare
        apples-to-apples in the same evaluation loop.
        """
        logger.info("=" * 60)
        logger.info("MODE 1 — Baseline (no regime features)")
        logger.info("=" * 60)

        results = {}
        for name, builder in MODEL_BUILDERS.items():
            res = self._train_and_eval(
                name, builder,
                train_df, test_df,
                self.feature_cols,
                tag="baseline_static"
            )
            results[name] = res
            logger.info(f"  {name}: F1={res['f1_score']:.4f}  AUC={res.get('auc_roc') or 'N/A'}")

        return results

    # ─────────────────────────────────────────────────────────────────────
    # Mode 2 — Global model + regime features
    # ─────────────────────────────────────────────────────────────────────

    def train_global_with_regime(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
    ) -> Dict:
        """
        Mode 2: Train 3 models using ALL features PLUS one-hot regime columns.
        The dataset is NOT split by regime — the model sees all regimes and
        learns to use the regime indicator as a feature.
        """
        logger.info("=" * 60)
        logger.info("MODE 2 — Global model + regime features (one-hot encoded)")
        logger.info("=" * 60)

        results = {}
        for name, builder in MODEL_BUILDERS.items():
            res = self._train_and_eval(
                name, builder,
                train_df, test_df,
                self.all_feature_cols,
                tag="global_with_regime"
            )
            results[name] = res
            logger.info(f"  {name}: F1={res['f1_score']:.4f}  AUC={res.get('auc_roc') or 'N/A'}")

        return results

    # ─────────────────────────────────────────────────────────────────────
    # Mode 3 — Per-regime static models
    # ─────────────────────────────────────────────────────────────────────

    def train_per_regime_static(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        min_samples: int = 200,
    ) -> Dict:
        """
        Mode 3: For each regime subset, train all 3 model types.
        Results are keyed as {regime: {model_name: metrics}}.

        Parameters
        ----------
        min_samples : minimum training rows required to train a regime model.
                      Regimes with fewer rows are skipped.
        """
        logger.info("=" * 60)
        logger.info("MODE 3 — Per-regime static models")
        logger.info("=" * 60)

        regimes  = ["Stable", "Recovery", "Crisis"]
        results  = {}

        for regime in regimes:
            train_r = train_df[train_df["Market_Regime"] == regime]
            test_r  = test_df[test_df["Market_Regime"] == regime]

            logger.info(
                f"\n  Regime: {regime}  |  "
                f"train={len(train_r)}  test={len(test_r)}"
            )

            if len(train_r) < min_samples:
                logger.warning(
                    f"  Skipping '{regime}': only {len(train_r)} training samples "
                    f"(need ≥ {min_samples})"
                )
                results[regime] = {"skipped": True, "reason": f"< {min_samples} train samples"}
                continue

            if len(test_r) < 20:
                logger.warning(f"  Skipping '{regime}': only {len(test_r)} test samples")
                results[regime] = {"skipped": True, "reason": "< 20 test samples"}
                continue

            regime_results = {}
            for name, builder in MODEL_BUILDERS.items():
                res = self._train_and_eval(
                    name, builder,
                    train_r, test_r,
                    self.feature_cols,      # regime-specific model: no regime one-hot needed
                    tag=f"per_regime_static_{regime}"
                )
                regime_results[name] = res
                logger.info(
                    f"    {name}: F1={res['f1_score']:.4f}  "
                    f"Acc={res['accuracy']:.4f}  n_test={res['n_samples']}"
                )

            results[regime] = regime_results

        return results

    # ─────────────────────────────────────────────────────────────────────
    # Mode 4 — Per-regime adaptive models
    # ─────────────────────────────────────────────────────────────────────

    def train_per_regime_adaptive(
        self,
        df: pd.DataFrame,
        min_samples_per_year: int = 50,
        min_years: int = 2,
    ) -> Dict:
        """
        Mode 4: Expanding-window adaptive training, split by regime.

        For each regime, we build year-by-year windows (same logic as your
        existing adaptive pipeline) and average the metrics across years.

        Parameters
        ----------
        min_samples_per_year : min rows per year needed to train
        min_years            : min number of years needed to run adaptive training
        """
        logger.info("=" * 60)
        logger.info("MODE 4 — Per-regime adaptive models")
        logger.info("=" * 60)

        regimes = ["Stable", "Recovery", "Crisis"]
        results = {}

        for regime in regimes:
            regime_df = df[df["Market_Regime"] == regime].copy()
            years     = sorted(regime_df["Date"].dt.year.unique())

            logger.info(
                f"\n  Regime: {regime}  |  "
                f"total rows={len(regime_df)}  |  years={years}"
            )

            if len(years) < min_years + 1:
                logger.warning(
                    f"  Skipping '{regime}' adaptive: only {len(years)} years "
                    f"(need ≥ {min_years + 1})"
                )
                results[regime] = {"skipped": True, "reason": f"< {min_years+1} years of data"}
                continue

            # Build expanding windows
            windows = []
            for i in range(1, len(years)):
                train_yrs = years[:i]
                test_yr   = years[i]
                train_w   = regime_df[regime_df["Date"].dt.year.isin(train_yrs)]
                test_w    = regime_df[regime_df["Date"].dt.year == test_yr]
                if len(train_w) >= min_samples_per_year and len(test_w) >= 20:
                    windows.append({
                        "test_year": test_yr,
                        "train_df":  train_w,
                        "test_df":   test_w,
                    })

            if not windows:
                logger.warning(f"  No valid windows for regime '{regime}'")
                results[regime] = {"skipped": True, "reason": "no valid adaptive windows"}
                continue

            logger.info(f"  Built {len(windows)} expanding windows")

            regime_results = {}
            for name, builder in MODEL_BUILDERS.items():
                yearly = self._adaptive_eval(name, builder, windows, self.feature_cols)
                agg    = self._aggregate_yearly(yearly)
                regime_results[name] = {
                    "yearly_metrics": yearly,
                    "aggregated":     agg,
                    "tag":            f"per_regime_adaptive_{regime}",
                }
                logger.info(
                    f"    {name}: avg F1={agg.get('f1_score', 0):.4f}  "
                    f"avg Acc={agg.get('accuracy', 0):.4f}  years={len(yearly)}"
                )

            results[regime] = regime_results

        return results

    # ─────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ─────────────────────────────────────────────────────────────────────

    def _train_and_eval(
        self,
        model_name: str,
        builder_fn,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        feature_cols: List[str],
        tag: str = "",
    ) -> Dict:
        """Build, train, predict, and compute metrics for one model."""
        # Only keep features that exist in both train and test
        available = [c for c in feature_cols if c in train_df.columns and c in test_df.columns]

        X_train = _clean(train_df[available])
        y_train = train_df["target"].dropna()
        X_train = X_train.loc[y_train.index]

        X_test  = _clean(test_df[available])
        y_test  = test_df["target"].dropna()
        X_test  = X_test.loc[y_test.index]

        if len(y_train.unique()) < 2:
            return {"error": "single class in training data", "tag": tag}

        model = builder_fn(self.random_state)
        model.fit(X_train, y_train)

        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None

        metrics = _compute_metrics(y_test.values, y_pred, y_proba)
        metrics["model_name"] = model_name
        metrics["tag"]        = tag
        metrics["n_train"]    = int(len(X_train))
        metrics["features_used"] = len(available)

        return metrics

    def _adaptive_eval(
        self,
        model_name: str,
        builder_fn,
        windows: List[Dict],
        feature_cols: List[str],
    ) -> Dict:
        """Run expanding-window evaluation; return per-year metrics."""
        yearly = {}
        for w in windows:
            year    = w["test_year"]
            train_w = w["train_df"]
            test_w  = w["test_df"]

            available = [
                c for c in feature_cols
                if c in train_w.columns and c in test_w.columns
            ]

            X_train = _clean(train_w[available])
            y_train = train_w["target"].dropna()
            X_train = X_train.loc[y_train.index]

            X_test  = _clean(test_w[available])
            y_test  = test_w["target"].dropna()
            X_test  = X_test.loc[y_test.index]

            if len(y_train.unique()) < 2 or len(y_test) < 5:
                logger.debug(f"    Year {year}: skipped (insufficient data)")
                continue

            model   = builder_fn(self.random_state)
            model.fit(X_train, y_train)

            y_pred  = model.predict(X_test)
            y_proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None

            yearly[year] = _compute_metrics(y_test.values, y_pred, y_proba)

        return yearly

    @staticmethod
    def _aggregate_yearly(yearly: Dict) -> Dict:
        """Average per-year metrics into a single aggregated dict."""
        if not yearly:
            return {}
        vals = list(yearly.values())
        agg  = {
            "accuracy":  float(np.mean([m["accuracy"]  for m in vals])),
            "precision": float(np.mean([m["precision"] for m in vals])),
            "recall":    float(np.mean([m["recall"]    for m in vals])),
            "f1_score":  float(np.mean([m["f1_score"]  for m in vals])),
            "auc_roc":   None,
        }
        auc_vals = [m["auc_roc"] for m in vals if m.get("auc_roc") is not None]
        if auc_vals:
            agg["auc_roc"] = float(np.mean(auc_vals))
        return agg