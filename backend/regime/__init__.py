"""
Regime-Based ML Extension Package
==================================
Adds regime detection and regime-aware training to the existing
Sri Lankan stock prediction pipeline.

Components:
  RegimeDetector        — volatility-quantile regime labeling
  RegimeFeatureEngineer — one-hot encoding of regime labels
  RegimeModelTrainer    — trains models across 4 experiment modes
  RegimeEvaluator       — comparison tables + feature importance

Entry-point:
  run_regime_experiment.py
"""

from .regime_detector          import RegimeDetector
from .regime_feature_engineer  import RegimeFeatureEngineer
from .regime_model_trainer     import RegimeModelTrainer
from .regime_evaluator         import RegimeEvaluator

__all__ = [
    "RegimeDetector",
    "RegimeFeatureEngineer",
    "RegimeModelTrainer",
    "RegimeEvaluator",
]