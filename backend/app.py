"""
Main Flask Application — v3.1
Fixes:
  1. CORS now allows all origins on ALL routes (including /health)
  2. dashboard_bp properly registered
  3. All blueprints confirmed wired
"""

from flask import Flask, jsonify
from flask_cors import CORS
import logging
import os

from config import config
from utils.logger import setup_logger

from api import market_bp, model_bp, experiment_bp, backtest_bp
from api.market_routes      import init_market_routes
from api.model_routes       import init_model_routes
from api.experiment_routes  import init_experiment_routes
from api.backtest_routes    import init_backtest_routes
from api.regime_routes      import regime_bp,    init_regime_routes
from api.dashboard_routes   import dashboard_bp, init_dashboard_routes

from scraping.live_scraper             import LiveMarketScraper
from scraping.cache_manager            import CacheManager
from preprocessing.data_loader         import DataLoader
from preprocessing.feature_engineering import FeatureEngineer
from models.model_registry             import ModelRegistry
from indicators.market_condition       import MarketConditionIndicator
from indicators.regime_classifier      import RegimeClassifier
from backtesting.backtest_engine       import BacktestEngine
from experiments.experiment_runner     import ExperimentRunner


def create_app(config_name="development"):
    app = Flask(__name__)
    app.config.from_object(config[config_name])
    cfg = config[config_name]

    logger = setup_logger(log_file=cfg.LOG_FILE, level=getattr(logging, cfg.LOG_LEVEL))
    logger.info("Starting Sri Lankan Stock Prediction System v3.1")

    # ── CORS: allow all origins on ALL routes including /health ──────────────
    CORS(app, resources={r"/*": {"origins": "*"}})

    # Ensure output directories exist
    for d in [
        cfg.DATA_DIR, cfg.RAW_DATA_DIR, cfg.PROCESSED_DATA_DIR,
        cfg.LIVE_DATA_DIR, cfg.MODEL_DIR,
        os.path.join(cfg.BASE_DIR, "results"),
        os.path.join(cfg.BASE_DIR, "results", "regime_experiment"),
        os.path.join(cfg.BASE_DIR, "results", "regime_experiment", "plots"),
    ]:
        os.makedirs(d, exist_ok=True)

    # ── Services ─────────────────────────────────────────────────────────────
    scraper           = LiveMarketScraper(cfg)
    cache_manager     = CacheManager(cfg)
    data_loader       = DataLoader(cfg)
    feature_engineer  = FeatureEngineer(cfg)
    model_registry    = ModelRegistry(cfg)
    market_condition  = MarketConditionIndicator(cfg)
    regime_classifier = RegimeClassifier(cfg)
    backtest_engine   = BacktestEngine(cfg)
    experiment_runner = ExperimentRunner(cfg)

    # ── Wire routes ───────────────────────────────────────────────────────────
    init_market_routes(
        scraper, cache_manager, market_condition, regime_classifier,
        feature_engineer=feature_engineer, cfg=cfg
    )
    init_model_routes(model_registry, feature_engineer, data_loader, cfg)
    init_experiment_routes(experiment_runner, cfg)
    init_backtest_routes(backtest_engine, cfg)
    init_regime_routes(cfg)
    init_dashboard_routes(cfg, feature_engineer=feature_engineer)

    # ── Register blueprints ───────────────────────────────────────────────────
    app.register_blueprint(market_bp,     url_prefix=f"{cfg.API_PREFIX}/market")
    app.register_blueprint(model_bp,      url_prefix=f"{cfg.API_PREFIX}/models")
    app.register_blueprint(experiment_bp, url_prefix=f"{cfg.API_PREFIX}/experiments")
    app.register_blueprint(backtest_bp,   url_prefix=f"{cfg.API_PREFIX}/backtest")
    app.register_blueprint(regime_bp,     url_prefix=f"{cfg.API_PREFIX}/regime")
    app.register_blueprint(dashboard_bp,  url_prefix=f"{cfg.API_PREFIX}/dashboard")

    # ── Index ─────────────────────────────────────────────────────────────────
    @app.route("/")
    def index():
        return jsonify({
            "name":    "Sri Lankan Stock Market Prediction API",
            "version": "3.1.0",
            "status":  "running",
            "endpoints": {
                "dashboard_stocks":    f"{cfg.API_PREFIX}/dashboard/stocks",
                "dashboard_predict":   f"{cfg.API_PREFIX}/dashboard/predict?ticker=JKH.N0000&date=2024-03-20",
                "dashboard_intraday":  f"{cfg.API_PREFIX}/dashboard/intraday/JKH.N0000",
                "dashboard_history":   f"{cfg.API_PREFIX}/dashboard/history/JKH.N0000?days=30",
                "live_market":         f"{cfg.API_PREFIX}/market/live",
                "model_comparison":    f"{cfg.API_PREFIX}/models/comparison",
                "regime_summary":      f"{cfg.API_PREFIX}/regime/summary",
                "backtest_results":    f"{cfg.API_PREFIX}/backtest/results",
            }
        })

    # ── Health ────────────────────────────────────────────────────────────────
    @app.route("/health")
    def health():
        r = os.path.join(cfg.BASE_DIR, "results")
        return jsonify({
            "status":           "healthy",
            "static_trained":   os.path.exists(os.path.join(r, "model_comparison.json")),
            "adaptive_trained": os.path.exists(os.path.join(r, "adaptive_results.json")),
            "regime_trained":   os.path.exists(os.path.join(r, "regime_experiment", "regime_comparison.csv")),
            "backtest_done":    os.path.exists(os.path.join(r, "backtest_results.json")),
        }), 200

    @app.errorhandler(404)
    def not_found(e):
        return jsonify({"status": "error", "message": "Endpoint not found"}), 404

    @app.errorhandler(500)
    def server_error(e):
        logger.error(f"500: {e}")
        return jsonify({"status": "error", "message": "Internal server error"}), 500

    return app

if __name__ == "__main__":
    app = create_app("development")
    app.run(host="0.0.0.0", port=5001, debug=True)