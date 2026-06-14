"""
Master Pipeline Script
Runs complete training, experiments, backtesting, and regime analysis.

Steps
-----
1.  Train all static (and adaptive) models             → train_all_models.py
    (also attaches Market_Regime labels to processed data)
2.  Run volatility/feature ablation experiments        → run_experiments.py
3.  Run backtest                                       → run_backtest.py
4.  Run full volatility-based regime pipeline          → run_regime_pipeline.py
    Modes: baseline | global+regime | per-regime static | per-regime adaptive
    Includes Experiment 3 (per-regime evaluation on best saved model)
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import logging
from datetime import datetime

from utils.logger import setup_logger

logger = setup_logger('master_pipeline', log_file='logs/master_pipeline.log')


def run_complete_pipeline():
    """Execute complete ML pipeline including regime experiment."""

    logger.info("=" * 60)
    logger.info("🚀 MASTER PIPELINE STARTED")
    logger.info("=" * 60)

    start_time = datetime.now()

    # ── Step 1: Train all models (now also labels regimes) ───────────────
    logger.info("\n📊 STEP 1/4: Training all models...")
    from scripts.train_all_models import ModelTrainer

    trainer = ModelTrainer('development')
    success = trainer.run()

    if not success:
        logger.error("❌ Training failed. Stopping pipeline.")
        return False

    # ── Step 2: Run feature/volatility ablation experiments ─────────────
    logger.info("\n🔬 STEP 2/4: Running experiments...")
    from scripts.run_experiments import RealExperimentRunner

    exp_runner = RealExperimentRunner('development')
    exp_runner.run_all_experiments()

    # ── Step 3: Run backtest ─────────────────────────────────────────────
    logger.info("\n📈 STEP 3/4: Running backtest...")
    from scripts.run_backtest import RealBacktestRunner

    backtest_runner = RealBacktestRunner('development')
    backtest_runner.run_backtest()

    # ── Step 4: Volatility-based regime experiment ───────────────────────
    logger.info("\n🧪 STEP 4/4: Running regime pipeline...")
    from scripts.run_regime_pipeline import RegimePipeline

    regime_pipeline = RegimePipeline('development')
    comparison_df   = regime_pipeline.run()

    duration = datetime.now() - start_time

    logger.info("=" * 60)
    logger.info(f"✅ MASTER PIPELINE COMPLETE in {duration}")
    logger.info("=" * 60)
    logger.info("\nResults saved to backend/results/")
    logger.info("Regime results: backend/results/regime_experiment/")
    logger.info("You can now start the Flask API server.")

    return True


if __name__ == '__main__':
    success = run_complete_pipeline()
    sys.exit(0 if success else 1)