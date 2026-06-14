from flask import Blueprint

# Create blueprints
market_bp = Blueprint('market', __name__)
model_bp = Blueprint('model', __name__)
experiment_bp = Blueprint('experiment', __name__)
backtest_bp = Blueprint('backtest', __name__)

# Import routes to register them
from . import market_routes
from . import model_routes
from . import experiment_routes
from . import backtest_routes

__all__ = ['market_bp', 'model_bp', 'experiment_bp', 'backtest_bp']