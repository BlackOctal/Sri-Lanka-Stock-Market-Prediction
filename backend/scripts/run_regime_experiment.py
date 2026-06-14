"""
Regime Experiment Runner
========================
Run from backend/ directory:
    cd backend
    python scripts/run_regime_experiment.py
"""

# ── MUST be first — before any other imports ──────────────────────────────────
import sys, os

# __file__ = .../backend/scripts/run_regime_experiment.py
# parent of scripts/ = backend/
_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REGIME_DIR  = os.path.join(_BACKEND_DIR, "regime")

sys.path.insert(0, _REGIME_DIR)
sys.path.insert(0, _BACKEND_DIR)

# ─────────────────────────────────────────────────────────────────────────────

import json
import logging
import pandas as pd
import numpy as np
from datetime import datetime

# Build config by reading paths directly from the project structure
# _BACKEND_DIR is already set above from __file__
class _Cfg:
    """Minimal config object derived from the actual project folder structure."""
    BASE_DIR           = _BACKEND_DIR
    DATA_DIR           = os.path.join(_BACKEND_DIR, "data")
    RAW_DATA_DIR       = os.path.join(_BACKEND_DIR, "data", "raw")
    PROCESSED_DATA_DIR = os.path.join(_BACKEND_DIR, "data", "processed")
    LIVE_DATA_DIR      = os.path.join(_BACKEND_DIR, "data", "live")
    MODEL_DIR          = os.path.join(_BACKEND_DIR, "models", "trained")
    LOG_LEVEL          = "INFO"

config_map = {"development": _Cfg(), "production": _Cfg(), "default": _Cfg()}
# stdlib logging — no dependency on utils.logger

from regime_detector         import RegimeDetector
from regime_feature_engineer import RegimeFeatureEngineer
from regime_model_trainer    import RegimeModelTrainer
from regime_evaluator        import RegimeEvaluator

# Configure stdlib logging (writes to console + log file)
os.makedirs("logs", exist_ok=True)
_log_formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
_file_handler  = logging.FileHandler("logs/regime_experiment.log")
_file_handler.setFormatter(_log_formatter)
_cons_handler  = logging.StreamHandler()
_cons_handler.setFormatter(_log_formatter)
logger = logging.getLogger("regime_experiment")
logger.setLevel(logging.INFO)
logger.handlers = []
logger.addHandler(_file_handler)
logger.addHandler(_cons_handler)


# ─────────────────────────────────────────────────────────────────────────────
# Main experiment class
# ─────────────────────────────────────────────────────────────────────────────

class RegimeExperiment:
    """Orchestrates the full regime-based ML experiment."""

    def __init__(self, config_name: str = "development"):
        self.cfg         = config_map[config_name]
        self.results_dir = os.path.join(self.cfg.BASE_DIR, "results")
        self.output_dir  = os.path.join(self.results_dir, "regime_experiment")
        os.makedirs(self.output_dir, exist_ok=True)

        self.detector    = RegimeDetector(window=20, q_low=0.33, q_high=0.66)
        self.rfe         = RegimeFeatureEngineer(mode="onehot")
        self.evaluator   = RegimeEvaluator()

        self.feature_cols        = None
        self.regime_feature_cols = None
        self.df                  = None
        self.train_df            = None
        self.test_df             = None

    # ─────────────────────────────────────────────────────────────────────
    # Step 1-3: Load data, detect regimes, encode features
    # ─────────────────────────────────────────────────────────────────────

    def load_and_label(self) -> None:
        """Load processed features, add rolling_vol + Market_Regime columns."""

        logger.info("=" * 60)
        logger.info("STEP 1: Loading processed data")
        logger.info("=" * 60)

        processed_file = os.path.join(
            self.cfg.PROCESSED_DATA_DIR, "features_engineered.csv"
        )
        feature_file = os.path.join(self.results_dir, "feature_columns.json")

        if not os.path.exists(processed_file):
            raise FileNotFoundError(
                f"Processed data not found: {processed_file}\n"
                "Run:  python scripts/train_all_models.py"
            )
        if not os.path.exists(feature_file):
            raise FileNotFoundError(
                f"feature_columns.json not found: {feature_file}\n"
                "Run:  python scripts/train_all_models.py"
            )

        df = pd.read_csv(processed_file, parse_dates=["Date"])
        with open(feature_file) as f:
            self.feature_cols = json.load(f)["features"]

        logger.info(
            f"Loaded {len(df):,} rows | {df['Ticker'].nunique()} tickers | "
            f"{len(self.feature_cols)} features"
        )

        # ── Step 2: Fit regime thresholds on training data only ───────────
        logger.info("\nSTEP 2: Regime detection (volatility-quantile)")
        df_sorted  = df.sort_values("Date").reset_index(drop=True)
        train_end  = int(len(df_sorted) * 0.6)
        train_sub  = df_sorted.iloc[:train_end]

        logger.info(
            f"  Fitting on {len(train_sub):,} training rows "
            f"(up to {train_sub['Date'].max().date()})"
        )
        self.detector.fit(train_sub)
        s = self.detector.summary()
        logger.info(f"  Thresholds → Stable < {s['thresh_stable_below']}  |  "
                    f"Crisis > {s['thresh_crisis_above']}")

        df_sorted = self.detector.transform(df_sorted)

        # ── Step 3: One-hot encode regime ─────────────────────────────────
        logger.info("\nSTEP 3: Encoding regime as one-hot features")
        df_sorted = self.rfe.add_regime_features(df_sorted)
        self.regime_feature_cols = self.rfe.get_regime_feature_cols()
        logger.info(f"  Regime columns added: {self.regime_feature_cols}")

        stats = self.rfe.regime_stats(df_sorted)
        logger.info(f"\n  Regime distribution:\n{stats.to_string(index=False)}\n")

        self.train_df = df_sorted.iloc[:train_end].copy()
        self.test_df  = df_sorted.iloc[train_end:].copy()
        self.df       = df_sorted

        logger.info(
            f"  Train: {len(self.train_df):,} rows "
            f"({self.train_df['Date'].min().date()} – {self.train_df['Date'].max().date()})"
        )
        logger.info(
            f"  Test:  {len(self.test_df):,} rows "
            f"({self.test_df['Date'].min().date()} – {self.test_df['Date'].max().date()})"
        )

    # ─────────────────────────────────────────────────────────────────────
    # Step 4: Train all four modes
    # ─────────────────────────────────────────────────────────────────────

    def run_all_modes(self) -> dict:
        if self.df is None:
            self.load_and_label()

        trainer = RegimeModelTrainer(
            feature_cols        = self.feature_cols,
            regime_feature_cols = self.regime_feature_cols,
            output_dir          = self.output_dir,
        )

        all_results = {}

        logger.info("\n" + "─" * 60)
        logger.info("MODE 1: Baseline — no regime features")
        logger.info("─" * 60)
        all_results["baseline"] = trainer.train_baseline(
            self.train_df, self.test_df
        )

        logger.info("\n" + "─" * 60)
        logger.info("MODE 2: Global model + regime one-hot features")
        logger.info("─" * 60)
        all_results["global_with_regime"] = trainer.train_global_with_regime(
            self.train_df, self.test_df
        )

        logger.info("\n" + "─" * 60)
        logger.info("MODE 3: Per-regime static models (3 regimes × 3 models)")
        logger.info("─" * 60)
        all_results["per_regime_static"] = trainer.train_per_regime_static(
            self.train_df, self.test_df
        )

        logger.info("\n" + "─" * 60)
        logger.info("MODE 4: Per-regime adaptive models (expanding window)")
        logger.info("─" * 60)
        all_results["per_regime_adaptive"] = trainer.train_per_regime_adaptive(
            self.df
        )

        return all_results

    # ─────────────────────────────────────────────────────────────────────
    # Step 5: Evaluate and save
    # ─────────────────────────────────────────────────────────────────────

    def evaluate_and_save(self, all_results: dict) -> pd.DataFrame:
        logger.info("\n" + "=" * 60)
        logger.info("STEP 5: Evaluation & comparison")
        logger.info("=" * 60)

        comparison_df = self.evaluator.build_comparison_table(all_results)

        logger.info("\nComputing per-regime feature importance ...")
        importance = self.evaluator.regime_feature_importance(
            df           = self.train_df,
            feature_cols = self.feature_cols,
        )

        self.evaluator.print_summary(comparison_df)

        saved = self.evaluator.save_results(
            all_results, comparison_df, importance, self.output_dir
        )

        return comparison_df

    # ─────────────────────────────────────────────────────────────────────
    # One-shot run
    # ─────────────────────────────────────────────────────────────────────

    def run(self) -> pd.DataFrame:
        logger.info("=" * 60)
        logger.info("REGIME-BASED ML EXPERIMENT — START")
        logger.info(f"Timestamp: {datetime.now().isoformat()}")
        logger.info("=" * 60)

        start = datetime.now()
        self.load_and_label()
        all_results   = self.run_all_modes()
        comparison_df = self.evaluate_and_save(all_results)

        logger.info(f"\n✅  COMPLETE  (took {datetime.now() - start})")
        logger.info(f"    Results in: {self.output_dir}")
        return comparison_df


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    exp        = RegimeExperiment("development")
    comparison = exp.run()

    print("\n" + "=" * 80)
    print("FINAL COMPARISON TABLE")
    print("=" * 80)
    pd.set_option("display.max_rows",    60)
    pd.set_option("display.max_columns", 15)
    pd.set_option("display.width",       160)
    print(comparison.to_string(index=False))
    print("=" * 80)
    sys.exit(0)