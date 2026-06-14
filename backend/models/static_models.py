"""
Static Models (M1, M2, M3)
Trained once on 2007-2018 data
"""

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import logging

from .base_model import BaseModel

logger = logging.getLogger(__name__)


class StaticLogisticRegression(BaseModel):
    """M1: Logistic Regression (Static)"""
    
    def __init__(self, config):
        super().__init__(config, "Logistic Regression (Static)")
    
    def build_model(self):
        """Build logistic regression with scaling"""
        return Pipeline([
            ('scaler', StandardScaler()),
            ('classifier', LogisticRegression(
                max_iter=1000,
                random_state=self.config.RANDOM_STATE,
                n_jobs=self.config.N_JOBS,
                class_weight='balanced'
            ))
        ])


class StaticRandomForest(BaseModel):
    """M2: Random Forest (Static)"""
    
    def __init__(self, config):
        super().__init__(config, "Random Forest (Static)")
    
    def build_model(self):
        """Build random forest classifier"""
        return RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=20,
            min_samples_leaf=10,
            random_state=self.config.RANDOM_STATE,
            n_jobs=self.config.N_JOBS,
            class_weight='balanced'
        )


class StaticGradientBoosting(BaseModel):
    """M3: Gradient Boosting (Static)"""
    
    def __init__(self, config):
        super().__init__(config, "Gradient Boosting (Static)")
    
    def build_model(self):
        """Build gradient boosting classifier"""
        return GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            min_samples_split=20,
            min_samples_leaf=10,
            random_state=self.config.RANDOM_STATE
        )