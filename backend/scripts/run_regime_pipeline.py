"""
Regime Pipeline — End-to-End Runner
=====================================
Single script that wires together the entire volatility-based regime
experiment on top of your already-trained models.

What it does
------------
1.  Loads the processed feature CSV + feature_columns.json produced by
    train_all_models.py.
2.  Fits RegimeDetector thresholds on the training portion (no leakage).
3.  Labels every row with Market_Regime (Stable / Recovery / Crisis).
4.  Encodes regime as one-hot features via RegimeFeatureEngineer.
5.  Runs RegimeModelTrainer in all four modes:
      Mode 1 — Baseline   (your existing features, no regime)
      Mode 2 — Global + regime features
      Mode 3 — Per-regime static  (one model per regime)
      Mode 4 — Per-regime adaptive (expanding window per regime)
6.  Evaluates with RegimeEvaluator, prints a summary table, saves JSON/CSV.
7.  Runs Experiment 3 (per-regime performance on your best static model).

Usage
-----
    cd backend
    python scripts/run_regime_pipeline.py

Prerequisites
-------------
    python scripts/train_all_models.py   # must be run first
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import logging
import joblib                      # models are saved with joblib, not pickle
import numpy as np
from datetime import datetime
import pandas as pd

from config import config
from utils.logger import setup_logger
from regime.regime_detector import RegimeDetector
from regime.regime_feature_engineer import RegimeFeatureEngineer
from regime.regime_model_trainer import RegimeModelTrainer
from regime.regime_evaluator import RegimeEvaluator
from experiments.exp3_regime_analysis import Experiment3

logger = setup_logger('regime_pipeline', log_file='logs/regime_pipeline.log')


class RegimePipeline:
    """
    Orchestrates the full volatility-based regime experiment.
    Reads from results produced by train_all_models.py.
    """

    def __init__(self, config_name: str = 'development'):
        self.cfg         = config[config_name]
        self.results_dir = os.path.join(self.cfg.BASE_DIR, 'results')
        self.output_dir  = os.path.join(self.results_dir, 'regime_experiment')
        os.makedirs(self.output_dir, exist_ok=True)

        # Initialise regime components from config
        self.detector = RegimeDetector(
            window=getattr(self.cfg, 'REGIME_WINDOW', 20),
            q_low=getattr(self.cfg,  'REGIME_Q_LOW',  0.33),
            q_high=getattr(self.cfg, 'REGIME_Q_HIGH', 0.66),
        )
        self.rfe = RegimeFeatureEngineer(
            mode=getattr(self.cfg, 'REGIME_ENCODING', 'onehot')
        )
        self.evaluator = RegimeEvaluator()

        self.df                  = None
        self.train_df            = None
        self.test_df             = None
        self.feature_cols        = None
        self.regime_feature_cols = None

    # -------------------------------------------------------------------------
    # Step 1: Load data and attach regime labels
    # -------------------------------------------------------------------------

    def load_and_label(self) -> None:
        """
        Load features_engineered.csv, fit regime thresholds on the
        training portion, and label every row.
        """
        logger.info("=" * 60)
        logger.info("STEP 1: Loading processed data")
        logger.info("=" * 60)

        processed_file = os.path.join(
            self.cfg.PROCESSED_DATA_DIR, 'features_engineered.csv'
        )
        feature_file = os.path.join(self.results_dir, 'feature_columns.json')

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

        df = pd.read_csv(processed_file, parse_dates=['Date'])
        with open(feature_file) as f:
            meta = json.load(f)

        self.feature_cols = meta['features']

        # If train_all_models already added regime columns, reuse them
        if 'detector' in meta and 'Market_Regime' in df.columns:
            logger.info(
                "  Market_Regime column already present in processed CSV — "
                "re-using stored thresholds."
            )
            d = meta['detector']
            self.detector.thresh_low  = d['thresh_stable_below']
            self.detector.thresh_high = d['thresh_crisis_above']
            self.detector._is_fitted  = True
            self.regime_feature_cols  = meta.get('regime_features', [])
        else:
            # Fit thresholds on training rows only (no leakage)
            logger.info(
                f"  Loaded {len(df):,} rows | "
                f"{df['Ticker'].nunique()} tickers | "
                f"{len(self.feature_cols)} features"
            )
            df_sorted     = df.sort_values('Date').reset_index(drop=True)
            train_end_idx = int(len(df_sorted) * 0.6)
            train_sub     = df_sorted.iloc[:train_end_idx]

            logger.info(
                f"\nSTEP 2: Fitting RegimeDetector on "
                f"{len(train_sub):,} training rows "
                f"(up to {train_sub['Date'].max().date()})"
            )
            self.detector.fit(train_sub)
            s = self.detector.summary()
            logger.info(
                f"  Thresholds => Stable < {s['thresh_stable_below']} | "
                f"Crisis > {s['thresh_crisis_above']}"
            )

            df_sorted = self.detector.transform(df_sorted)

            logger.info("\nSTEP 3: Encoding regime features")
            df_sorted = self.rfe.add_regime_features(df_sorted)
            self.regime_feature_cols = self.rfe.get_regime_feature_cols()
            logger.info(f"  Regime columns: {self.regime_feature_cols}")

            df = df_sorted

        # Chronological train / test split (60 / 40)
        df_sorted     = df.sort_values('Date').reset_index(drop=True)
        train_end_idx = int(len(df_sorted) * 0.6)

        self.train_df = df_sorted.iloc[:train_end_idx].copy()
        self.test_df  = df_sorted.iloc[train_end_idx:].copy()
        self.df       = df_sorted

        logger.info(
            f"\n  Train: {len(self.train_df):,} rows "
            f"({self.train_df['Date'].min().date()} to {self.train_df['Date'].max().date()})"
        )
        logger.info(
            f"  Test:  {len(self.test_df):,} rows "
            f"({self.test_df['Date'].min().date()} to {self.test_df['Date'].max().date()})"
        )

        for split_name, split_df in [('Train', self.train_df), ('Test', self.test_df)]:
            dist = split_df['Market_Regime'].value_counts()
            logger.info(f"\n  {split_name} regime distribution:\n{dist.to_string()}")

    # -------------------------------------------------------------------------
    # Step 2: Run all four training modes
    # -------------------------------------------------------------------------

    def run_all_modes(self) -> dict:
        """Train models in all four regime experiment modes."""
        if self.df is None:
            self.load_and_label()

        trainer = RegimeModelTrainer(
            feature_cols=self.feature_cols,
            regime_feature_cols=self.regime_feature_cols or [],
            output_dir=self.output_dir,
        )

        all_results = {}

        logger.info("\n" + "-" * 60)
        logger.info("MODE 1: Baseline — existing features, no regime")
        logger.info("-" * 60)
        all_results['baseline'] = trainer.train_baseline(
            self.train_df, self.test_df
        )

        logger.info("\n" + "-" * 60)
        logger.info("MODE 2: Global model + regime on e-hot features")
        logger.info("-" * 60)
        all_results['global_with_regime'] = trainer.train_global_with_regime(
            self.train_df, self.test_df
        )

        logger.info("\n" + "-" * 60)
        logger.info("MODE 3: Per-regime static models")
        logger.info("-" * 60)
        all_results['per_regime_static'] = trainer.train_per_regime_static(
            self.train_df, self.test_df
        )

        logger.info("\n" + "-" * 60)
        logger.info("MODE 4: Per-regime adaptive models")
        logger.info("-" * 60)
        all_results['per_regime_adaptive'] = trainer.train_per_regime_adaptive(
            self.df
        )

        return all_results

    # -------------------------------------------------------------------------
    # Step 3: Evaluate and save
    # -------------------------------------------------------------------------

    def evaluate_and_save(self, all_results: dict) -> pd.DataFrame:
        """Build comparison table, run feature importance, save outputs."""
        logger.info("\n" + "=" * 60)
        logger.info("STEP 5: Evaluation & comparison")
        logger.info("=" * 60)

        comparison_df = self.evaluator.build_comparison_table(all_results)

        logger.info("\nComputing per-regime feature importance...")
        importance = self.evaluator.regime_feature_importance(
            df=self.train_df,
            feature_cols=self.feature_cols,
        )

        self.evaluator.print_summary(comparison_df)

        self.evaluator.save_results(
            all_results, comparison_df, importance, self.output_dir
        )

        return comparison_df

    # -------------------------------------------------------------------------
    # Step 4: Experiment 3 — per-regime evaluation on best static model
    # -------------------------------------------------------------------------

    def run_experiment3(self) -> dict:
        """
        Load the best static model saved by train_all_models.py and run
        the per-regime performance analysis (Experiment 3).

        ROOT CAUSE of the original error
        ----------------------------------
        base_model.save() stores a joblib DICT:
            {'model': sklearn_estimator, 'model_name': str, ...}

        The old code used pickle.load() which returned that whole dict,
        then passed it straight to exp3.run() as the 'model' argument.
        When exp3 called model.predict(), it got:
            AttributeError: 'dict' object has no attribute 'predict'
        (or numpy.ndarray if joblib deserialized it differently).

        The fix: use joblib.load() AND then extract data['model'].
        """
        logger.info("\n" + "=" * 60)
        logger.info("STEP 6: Experiment 3 — per-regime model evaluation")
        logger.info("=" * 60)

        # Try candidates in order: RF (m2) is usually best, then GB (m3), LR (m1)
        model_candidates = ['m2_model.pkl', 'm3_model.pkl', 'm1_model.pkl']
        model      = None
        model_name = None

        for candidate in model_candidates:
            model_path = os.path.join(
                self.cfg.MODEL_DIR, 'static', candidate
            )
            if not os.path.exists(model_path):
                continue
            try:
                # IMPORTANT: use joblib, not pickle
                model_data = joblib.load(model_path)

                # base_model.save() wraps the estimator in a dict
                if isinstance(model_data, dict) and 'model' in model_data:
                    model      = model_data['model']
                    model_name = model_data.get('model_name', candidate)
                else:
                    # Fallback: estimator was stored directly
                    model      = model_data
                    model_name = candidate

                logger.info(f"  Loaded '{model_name}' from: {model_path}")
                break

            except Exception as e:
                logger.warning(f"  Could not load {candidate}: {e}")
                continue

        if model is None:
            logger.warning(
                "  No saved static model found in "
                f"{os.path.join(self.cfg.MODEL_DIR, 'static')}. "
                "Skipping Experiment 3."
            )
            return {}

        exp3    = Experiment3(self.cfg)
        results = exp3.run(
            model=model,
            train_df=self.train_df,
            test_df=self.test_df,
            feature_cols=self.feature_cols,
        )

        # Save Experiment 3 results to JSON
        out_path = os.path.join(self.output_dir, 'exp3_regime_analysis.json')
        try:
            def _json_safe(obj):
                if isinstance(obj, (np.integer,)):  return int(obj)
                if isinstance(obj, (np.floating,)): return float(obj)
                if isinstance(obj, np.ndarray):     return obj.tolist()
                if isinstance(obj, pd.DataFrame):   return obj.to_dict(orient='records')
                raise TypeError(type(obj))

            with open(out_path, 'w') as f:
                json.dump(results, f, indent=2, default=_json_safe)
            logger.info(f"  Experiment 3 results saved to {out_path}")
        except Exception as e:
            logger.warning(f"  Could not serialise Experiment 3 results: {e}")

        # Print per-regime summary
        logger.info("\n  Regime performance summary (Experiment 3):")
        for regime, data in results.get('regime_results', {}).items():
            m = data['metrics']
            logger.info(
                f"    {regime:<12}  "
                f"Acc={m['accuracy']:.4f}  "
                f"F1={m['f1_score']:.4f}  "
                f"AUC={m.get('auc_roc') or 'N/A'}"
                f"  n={data['num_samples']}"
            )

        logger.info(f"\n  Conclusion: {results.get('conclusion', '')}")
        return results

    # -------------------------------------------------------------------------
    # Main entry point
    # -------------------------------------------------------------------------

    def run(self) -> pd.DataFrame:
        """Run the complete regime pipeline end-to-end."""
        logger.info("=" * 60)
        logger.info("REGIME-BASED ML PIPELINE — START")
        logger.info(f"Timestamp: {datetime.now().isoformat()}")
        logger.info("=" * 60)

        start = datetime.now()

        self.load_and_label()
        all_results   = self.run_all_modes()
        comparison_df = self.evaluate_and_save(all_results)
        self.run_experiment3()

        duration = datetime.now() - start
        logger.info(f"\n✅  REGIME PIPELINE COMPLETE  (took {duration})")
        logger.info(f"    Results saved to: {self.output_dir}")

        return comparison_df


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

if __name__ == '__main__':
    pipeline   = RegimePipeline('development')
    comparison = pipeline.run()

    print("\n" + "=" * 80)
    print("FINAL REGIME COMPARISON TABLE")
    print("=" * 80)
    pd.set_option('display.max_rows',    60)
    pd.set_option('display.max_columns', 15)
    pd.set_option('display.width',       160)
    print(comparison.to_string(index=False))
    print("=" * 80)
    sys.exit(0)