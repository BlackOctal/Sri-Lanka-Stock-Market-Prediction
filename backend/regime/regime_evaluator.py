"""
Regime Evaluator
================
Aggregates results from all four training modes and produces:

  1. A flat comparison DataFrame (all model variants in one table)
  2. Per-regime breakdown pivot (how each model performs per regime)
  3. Feature importance per regime (for tree-based models)
  4. Summary highlighting best model per regime and vs baseline

The evaluator is output-only — it does not retrain anything.
It processes result dicts returned by RegimeModelTrainer.

Usage:
    evaluator = RegimeEvaluator()
    comparison_df = evaluator.build_comparison_table(all_results)
    evaluator.print_summary(comparison_df)
    evaluator.save_results(all_results, comparison_df, importance, output_dir)
"""

import os
import json
import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from datetime import datetime

logger = logging.getLogger(__name__)

METRICS  = ["accuracy", "precision", "recall", "f1_score", "auc_roc"]
REGIMES  = ["Stable", "Recovery", "Crisis"]


class RegimeEvaluator:
    """Aggregates and formats regime experiment results."""

    # ─────────────────────────────────────────────────────────────────────
    # Build flat comparison table
    # ─────────────────────────────────────────────────────────────────────

    def build_comparison_table(self, all_results: Dict) -> pd.DataFrame:
        """
        Build a flat comparison DataFrame from the nested results dict.

        Expected keys in all_results:
            'baseline'            → {model_name: metrics_dict}
            'global_with_regime'  → {model_name: metrics_dict}
            'per_regime_static'   → {regime: {model_name: metrics_dict}}
            'per_regime_adaptive' → {regime: {model_name: {yearly, aggregated}}}

        Returns
        -------
        DataFrame with one row per (Experiment, Regime, Model) combination.
        """
        rows = []

        # Mode 1 — Baseline
        for model_name, m in all_results.get("baseline", {}).items():
            rows.append(self._flat_row("Baseline (no regime)", "ALL", model_name, m))

        # Mode 2 — Global + regime features
        for model_name, m in all_results.get("global_with_regime", {}).items():
            rows.append(self._flat_row("Global + regime features", "ALL", model_name, m))

        # Mode 3 — Per-regime static
        for regime, regime_data in all_results.get("per_regime_static", {}).items():
            if isinstance(regime_data, dict) and regime_data.get("skipped"):
                rows.append({
                    "Experiment": "Per-regime static",
                    "Regime": regime, "Model": "—",
                    **{m: None for m in METRICS},
                    "n_samples": None, "n_train": None,
                    "note": regime_data.get("reason", "skipped"),
                })
                continue
            for model_name, m in regime_data.items():
                rows.append(self._flat_row("Per-regime static", regime, model_name, m))

        # Mode 4 — Per-regime adaptive
        for regime, regime_data in all_results.get("per_regime_adaptive", {}).items():
            if isinstance(regime_data, dict) and regime_data.get("skipped"):
                rows.append({
                    "Experiment": "Per-regime adaptive",
                    "Regime": regime, "Model": "—",
                    **{m: None for m in METRICS},
                    "n_samples": None, "n_train": None,
                    "note": regime_data.get("reason", "skipped"),
                })
                continue
            for model_name, m in regime_data.items():
                agg = m.get("aggregated", {})
                rows.append(self._flat_row("Per-regime adaptive", regime, model_name, agg))

        df = pd.DataFrame(rows)
        for col in METRICS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").round(4)

        return df

    # ─────────────────────────────────────────────────────────────────────
    # Per-regime breakdown pivot
    # ─────────────────────────────────────────────────────────────────────

    def regime_breakdown(self, comparison_df: pd.DataFrame) -> pd.DataFrame:
        """
        Pivot the comparison table to show per-regime F1 scores.
        Useful for quickly comparing Crisis vs Stable performance.
        """
        pivot = (
            comparison_df
            .dropna(subset=["f1_score"])
            .pivot_table(
                index=["Experiment", "Model"],
                columns="Regime",
                values="f1_score",
                aggfunc="mean",
            )
            .round(4)
            .reset_index()
        )
        return pivot

    # ─────────────────────────────────────────────────────────────────────
    # Feature importance per regime
    # ─────────────────────────────────────────────────────────────────────

    def regime_feature_importance(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        random_state: int = 42,
        top_n: int = 20,
    ) -> Dict[str, pd.DataFrame]:
        """
        Train a dedicated Random Forest per regime subset and extract
        feature importances. Answers: "which features matter most when the
        market is in Crisis vs Stable?"

        Parameters
        ----------
        df           : processed DataFrame with 'Market_Regime' + 'target'
        feature_cols : your standard feature columns
        top_n        : number of top features to keep per regime

        Returns
        -------
        Dict mapping regime_name → DataFrame(feature, importance)
        """
        from sklearn.ensemble import RandomForestClassifier

        importance_by_regime = {}

        for regime in REGIMES:
            sub = df[df["Market_Regime"] == regime].dropna(subset=["target"])

            if len(sub) < 100:
                logger.warning(
                    f"Feature importance: skipping '{regime}' — only {len(sub)} samples"
                )
                continue

            available = [c for c in feature_cols if c in sub.columns]
            X = sub[available].replace([np.inf, -np.inf], np.nan).fillna(0)
            y = sub["target"]

            if len(y.unique()) < 2:
                continue

            rf = RandomForestClassifier(
                n_estimators=100, max_depth=10,
                random_state=random_state, n_jobs=-1,
                class_weight="balanced"
            )
            rf.fit(X, y)

            fi_df = pd.DataFrame({
                "feature":    available,
                "importance": rf.feature_importances_,
            }).sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)

            importance_by_regime[regime] = fi_df
            logger.info(
                f"[FeatureImportance] {regime}: "
                f"top = {fi_df.iloc[0]['feature']} ({fi_df.iloc[0]['importance']:.4f})"
            )

        return importance_by_regime

    # ─────────────────────────────────────────────────────────────────────
    # Summary printer
    # ─────────────────────────────────────────────────────────────────────

    def print_summary(self, comparison_df: pd.DataFrame) -> None:
        """Print a structured summary to logger."""
        logger.info("\n" + "=" * 80)
        logger.info("  REGIME-AWARE ML — EXPERIMENT SUMMARY")
        logger.info("=" * 80)

        valid = comparison_df.dropna(subset=["f1_score"])
        if len(valid) == 0:
            logger.info("No valid results to summarise.")
            return

        # Best overall
        best_row = valid.loc[valid["f1_score"].idxmax()]
        logger.info(
            f"\n  Best overall F1={best_row['f1_score']:.4f}  "
            f"→  [{best_row['Experiment']}] Regime={best_row['Regime']} "
            f"Model={best_row['Model']}"
        )

        # Best per regime
        logger.info("\n  Best per regime:")
        for regime in REGIMES + ["ALL"]:
            sub = valid[valid["Regime"] == regime]
            if len(sub) == 0:
                continue
            row = sub.loc[sub["f1_score"].idxmax()]
            logger.info(
                f"    {regime:<12} F1={row['f1_score']:.4f}  "
                f"({row['Experiment']} | {row['Model']})"
            )

        # Baseline vs Global+Regime
        baseline_f1 = valid[valid["Experiment"] == "Baseline (no regime)"]["f1_score"].mean()
        regime_f1   = valid[valid["Experiment"] == "Global + regime features"]["f1_score"].mean()
        if baseline_f1 > 0 and regime_f1 > 0:
            delta = (regime_f1 - baseline_f1) / baseline_f1 * 100
            logger.info(
                f"\n  Adding regime features: "
                f"avg F1 {baseline_f1:.4f} → {regime_f1:.4f}  "
                f"({'↑' if delta > 0 else '↓'}{abs(delta):.2f}%)"
            )

        # Full table
        logger.info("\n  Full comparison table:")
        pd.set_option("display.max_rows", 60)
        pd.set_option("display.width", 150)
        logger.info("\n" + comparison_df.to_string(index=False))
        logger.info("=" * 80)

    # ─────────────────────────────────────────────────────────────────────
    # Save results
    # ─────────────────────────────────────────────────────────────────────

    def save_results(
        self,
        all_results: Dict,
        comparison_df: pd.DataFrame,
        importance_by_regime: Optional[Dict],
        output_dir: str,
    ) -> Dict[str, str]:
        """
        Save all outputs to disk. Returns a dict of {label: filepath}.

        Files written:
          regime_comparison.csv/.json  — flat comparison table
          regime_breakdown.csv         — per-regime F1 pivot
          feature_importance_*.csv     — per-regime feature rankings
          regime_raw_results.json      — full nested results (for API)
        """
        os.makedirs(output_dir, exist_ok=True)
        saved = {}

        # Flat comparison CSV + JSON
        csv_p = os.path.join(output_dir, "regime_comparison.csv")
        comparison_df.to_csv(csv_p, index=False)
        saved["comparison_csv"] = csv_p

        json_p = os.path.join(output_dir, "regime_comparison.json")
        comparison_df.to_json(json_p, orient="records", indent=2)
        saved["comparison_json"] = json_p

        # Regime breakdown pivot
        bd_df = self.regime_breakdown(comparison_df)
        bd_p  = os.path.join(output_dir, "regime_breakdown.csv")
        bd_df.to_csv(bd_p, index=False)
        saved["breakdown_csv"] = bd_p

        # Feature importance per regime
        if importance_by_regime:
            for regime, fi_df in importance_by_regime.items():
                fp = os.path.join(output_dir, f"feature_importance_{regime.lower()}.csv")
                fi_df.to_csv(fp, index=False)
                saved[f"feature_importance_{regime}"] = fp

        # Raw nested results
        raw_p = os.path.join(output_dir, "regime_raw_results.json")
        with open(raw_p, "w") as f:
            json.dump(self._serialisable(all_results), f, indent=2)
        saved["raw_results_json"] = raw_p

        logger.info(f"[RegimeEvaluator] Saved {len(saved)} output files to: {output_dir}")
        for label, path in saved.items():
            logger.info(f"  {label}: {path}")

        return saved

    # ─────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ─────────────────────────────────────────────────────────────────────

    @staticmethod
    def _flat_row(experiment, regime, model_name, m):
        return {
            "Experiment": experiment,
            "Regime":     regime,
            "Model":      model_name,
            "accuracy":   m.get("accuracy"),
            "precision":  m.get("precision"),
            "recall":     m.get("recall"),
            "f1_score":   m.get("f1_score"),
            "auc_roc":    m.get("auc_roc"),
            "n_samples":  m.get("n_samples"),
            "n_train":    m.get("n_train"),
        }

    @staticmethod
    def _serialisable(obj):
        # Convert dict — also stringify keys that are numpy int types
        if isinstance(obj, dict):
            return {
                (int(k) if isinstance(k, (np.integer,)) else
                 float(k) if isinstance(k, (np.floating,)) else
                 str(k) if not isinstance(k, (str, int, float, bool, type(None))) else k):
                RegimeEvaluator._serialisable(v)
                for k, v in obj.items()
            }
        if isinstance(obj, list):
            return [RegimeEvaluator._serialisable(v) for v in obj]
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.ndarray,)):
            return obj.tolist()
        if isinstance(obj, (pd.DataFrame,)):
            return obj.to_dict("records")
        if isinstance(obj, pd.Series):
            return obj.tolist()
        # Handle any other non-serialisable type gracefully
        try:
            import json as _j; _j.dumps(obj)
            return obj
        except (TypeError, ValueError):
            return str(obj)