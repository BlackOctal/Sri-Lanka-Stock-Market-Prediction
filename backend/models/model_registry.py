"""
Model Registry
Manages all models and provides unified interface
"""

import logging
from typing import Dict, List
import os

from .static_models import StaticLogisticRegression, StaticRandomForest, StaticGradientBoosting
from .adaptive_models import AdaptiveLogisticRegression, AdaptiveRandomForest, AdaptiveGradientBoosting

logger = logging.getLogger(__name__)


class ModelRegistry:
    """Central registry for all models"""
    
    def __init__(self, config):
        self.config = config
        self.static_models = {}
        self.adaptive_models = {}
        
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize all model instances"""
        # Static models
        self.static_models['M1'] = StaticLogisticRegression(self.config)
        self.static_models['M2'] = StaticRandomForest(self.config)
        self.static_models['M3'] = StaticGradientBoosting(self.config)
        
        # Adaptive models
        self.adaptive_models['M4'] = AdaptiveLogisticRegression(self.config)
        self.adaptive_models['M5'] = AdaptiveRandomForest(self.config)
        self.adaptive_models['M6'] = AdaptiveGradientBoosting(self.config)
        
        logger.info("Model registry initialized with 6 models")
    
    def get_static_model(self, model_id: str):
        """Get static model by ID"""
        if model_id not in self.static_models:
            raise ValueError(f"Invalid static model ID: {model_id}")
        return self.static_models[model_id]
    
    def get_adaptive_model(self, model_id: str):
        """Get adaptive model by ID"""
        if model_id not in self.adaptive_models:
            raise ValueError(f"Invalid adaptive model ID: {model_id}")
        return self.adaptive_models[model_id]
    
    def get_all_static_models(self) -> Dict:
        """Get all static models"""
        return self.static_models
    
    def get_all_adaptive_models(self) -> Dict:
        """Get all adaptive models"""
        return self.adaptive_models
    
    def save_all_models(self):
        """Save all trained models to disk"""
        logger.info("Saving all models...")
        
        # Save static models
        static_dir = os.path.join(self.config.MODEL_DIR, 'static')
        os.makedirs(static_dir, exist_ok=True)
        
        for model_id, model in self.static_models.items():
            if model.is_trained:
                filepath = os.path.join(static_dir, f"{model_id.lower()}.pkl")
                model.save(filepath)
        
        # Save adaptive models
        adaptive_dir = os.path.join(self.config.MODEL_DIR, 'adaptive')
        os.makedirs(adaptive_dir, exist_ok=True)
        
        for model_id, model in self.adaptive_models.items():
            if model.is_trained:
                for year in model.yearly_models.keys():
                    filepath = os.path.join(
                        adaptive_dir, 
                        f"{model_id.lower()}_{year}.pkl"
                    )
                    # Save yearly model data
                    import joblib
                    joblib.dump(model.yearly_models[year], filepath)
        
        logger.info("All models saved")
    
    def load_all_models(self):
        """Load all models from disk"""
        logger.info("Loading models from disk...")
        
        # Load static models
        static_dir = os.path.join(self.config.MODEL_DIR, 'static')
        
        for model_id in self.static_models.keys():
            filepath = os.path.join(static_dir, f"{model_id.lower()}.pkl")
            if os.path.exists(filepath):
                self.static_models[model_id].load(filepath)
                logger.info(f"Loaded {model_id}")
        
        # Load adaptive models
        adaptive_dir = os.path.join(self.config.MODEL_DIR, 'adaptive')
        
        for model_id in self.adaptive_models.keys():
            # Load all yearly models
            import joblib
            for year in range(2019, 2025):
                filepath = os.path.join(
                    adaptive_dir,
                    f"{model_id.lower()}_{year}.pkl"
                )
                if os.path.exists(filepath):
                    self.adaptive_models[model_id].yearly_models[year] = joblib.load(filepath)
                    self.adaptive_models[model_id].is_trained = True
        
        logger.info("Model loading complete")