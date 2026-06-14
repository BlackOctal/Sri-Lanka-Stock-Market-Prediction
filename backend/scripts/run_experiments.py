"""
REAL Experiment Runner
Runs all experiments with real trained models
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import json
from datetime import datetime
import logging

from config import config
from utils.logger import setup_logger
from experiments.experiment_runner import ExperimentRunner
from models.model_registry import ModelRegistry
from preprocessing.data_loader import DataLoader
from preprocessing.feature_engineering import FeatureEngineer

logger = setup_logger('experiments', log_file='logs/experiments.log')


class RealExperimentRunner:
    """Run all experiments with real data"""
    
    def __init__(self, config_name='development'):
        self.cfg = config[config_name]
        self.results_dir = os.path.join(self.cfg.BASE_DIR, 'results')
        
        # Load processed data
        self.processed_file = os.path.join(
            self.cfg.PROCESSED_DATA_DIR,
            'features_engineered.csv'
        )
        
        # Load feature columns
        feature_file = os.path.join(self.results_dir, 'feature_columns.json')
        with open(feature_file, 'r') as f:
            self.feature_cols = json.load(f)['features']
        
        # Initialize components
        self.model_registry = ModelRegistry(self.cfg)
        self.experiment_runner = ExperimentRunner(self.cfg)
        
        # Load trained models
        self.load_trained_models()
    
    def load_trained_models(self):
        """Load all trained models from disk"""
        logger.info("Loading trained models...")
        
        # Load static models
        for model_id in ['M1', 'M2', 'M3']:
            model_path = os.path.join(
                self.cfg.MODEL_DIR,
                'static',
                f'{model_id.lower()}_model.pkl'
            )
            if os.path.exists(model_path):
                model = self.model_registry.get_static_model(model_id)
                model.load(model_path)
                logger.info(f"Loaded {model_id}")
        
        # Load adaptive models
        import joblib
        for model_id in ['M4', 'M5', 'M6']:
            model = self.model_registry.get_adaptive_model(model_id)
            for year in range(2019, 2025):
                model_path = os.path.join(
                    self.cfg.MODEL_DIR,
                    'adaptive',
                    f'{model_id.lower()}_{year}_model.pkl'
                )
                if os.path.exists(model_path):
                    model.yearly_models[year] = joblib.load(model_path)
                    model.is_trained = True
        
        logger.info("All models loaded")
    
    def run_all_experiments(self):
        """Execute all experiments"""
        logger.info("=" * 60)
        logger.info("RUNNING ALL EXPERIMENTS")
        logger.info("=" * 60)
        
        # Load data
        df = pd.read_csv(self.processed_file, parse_dates=['Date'])
        
        # Split data
        train_df = df[df['Date'] <= self.cfg.TRAIN_END]
        test_df = df[df['Date'] >= self.cfg.TEST_START]
        
        # Get models
        static_models = self.model_registry.get_all_static_models()
        adaptive_models = self.model_registry.get_all_adaptive_models()
        
        # RUN REAL EXPERIMENTS
        results = self.experiment_runner.run_all_experiments(
            static_models,
            adaptive_models,
            train_df,
            test_df,
            self.feature_cols
        )
        
        # Save results
        self.save_experiment_results(results)
        
        return results
    
    def save_experiment_results(self, results):
        """Save experiment results to JSON"""
        
        # Convert numpy types to native Python
        def convert_types(obj):
            if isinstance(obj, dict):
                return {k: convert_types(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_types(v) for v in obj]
            elif hasattr(obj, 'item'):  # numpy types
                return obj.item()
            elif hasattr(obj, 'tolist'):  # numpy arrays
                return obj.tolist()
            else:
                return obj
        
        results_clean = convert_types(results)
        results_clean['timestamp'] = datetime.now().isoformat()
        
        # Save each experiment
        for exp_name, exp_data in results_clean.items():
            if 'exp' in exp_name:
                output_file = os.path.join(self.results_dir, f'{exp_name}.json')
                with open(output_file, 'w') as f:
                    json.dump(exp_data, f, indent=2)
                logger.info(f"Saved {output_file}")


if __name__ == '__main__':
    runner = RealExperimentRunner('development')
    results = runner.run_all_experiments()
    logger.info("✅ All experiments complete")