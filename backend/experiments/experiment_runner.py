"""
Experiment Runner
Orchestrates all experiments
"""

import logging
from typing import Dict
import pandas as pd

from .exp1_static_vs_adaptive import Experiment1
from .exp2_volatility_ablation import Experiment2
from .exp3_regime_analysis import Experiment3

logger = logging.getLogger(__name__)


class ExperimentRunner:
    """Run all experiments"""
    
    def __init__(self, config):
        self.config = config
        self.exp1 = Experiment1(config)
        self.exp2 = Experiment2(config)
        self.exp3 = Experiment3(config)
    
    def run_all_experiments(
        self,
        static_models: Dict,
        adaptive_models: Dict,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        feature_cols: list
    ) -> Dict:
        """
        Run all three experiments
        
        Returns:
            Combined results
        """
        logger.info("Starting all experiments...")
        
        results = {}
        
        # Experiment 1
        try:
            logger.info("=" * 60)
            results['exp1_static_vs_adaptive'] = self.exp1.run(
                static_models,
                adaptive_models,
                test_df,
                feature_cols
            )
        except Exception as e:
            logger.error(f"Experiment 1 failed: {e}")
            results['exp1_static_vs_adaptive'] = {'error': str(e)}
        
        # Experiment 2
        try:
            logger.info("=" * 60)
            results['exp2_volatility_ablation'] = self.exp2.run(
                train_df,
                test_df,
                feature_cols
            )
        except Exception as e:
            logger.error(f"Experiment 2 failed: {e}")
            results['exp2_volatility_ablation'] = {'error': str(e)}
        
        # Experiment 3 (use best adaptive model)
        try:
            logger.info("=" * 60)
            best_model = list(adaptive_models.values())[0]  # Use first adaptive model
            results['exp3_regime_analysis'] = self.exp3.run(
                best_model,
                test_df,
                feature_cols
            )
        except Exception as e:
            logger.error(f"Experiment 3 failed: {e}")
            results['exp3_regime_analysis'] = {'error': str(e)}
        
        logger.info("=" * 60)
        logger.info("All experiments complete")
        
        return results