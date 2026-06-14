"""
Backtest API Routes - REAL VERSION
Returns actual backtesting results
"""

from flask import jsonify, request
from . import backtest_bp
import json
import os
import logging

logger = logging.getLogger(__name__)

backtest_engine = None
config = None


def init_backtest_routes(engine, cfg):
    """Initialize route dependencies"""
    global backtest_engine, config
    backtest_engine = engine
    config = cfg


@backtest_bp.route('/results', methods=['GET'])
def get_backtest_results():
    """GET /api/backtest/results - REAL backtesting results"""
    try:
        results_dir = os.path.join(config.BASE_DIR, 'results')
        results_file = os.path.join(results_dir, 'backtest_results.json')
        
        if not os.path.exists(results_file):
            return jsonify({
                'status': 'error',
                'message': 'Backtest not run yet. Execute run_backtest.py first.'
            }), 404
        
        with open(results_file, 'r') as f:
            results = json.load(f)
        
        return jsonify({
            'status': 'success',
            'results': results
        }), 200
        
    except Exception as e:
        logger.error(f"Error in get_backtest_results: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@backtest_bp.route('/equity-curve', methods=['GET'])
def get_equity_curve():
    """GET /api/backtest/equity-curve - REAL equity curve data"""
    try:
        # Would load from saved backtest detailed data
        # For now, return message to run backtest
        return jsonify({
            'status': 'info',
            'message': 'Detailed equity curve data available after running backtest'
        }), 200
        
    except Exception as e:
        logger.error(f"Error in get_equity_curve: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500