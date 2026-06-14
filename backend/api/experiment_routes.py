"""
Experiment API Routes - REAL VERSION
Loads actual experiment results from JSON files
"""

from flask import jsonify, request
from . import experiment_bp
import json
import os
import logging

logger = logging.getLogger(__name__)

experiment_runner = None
config = None


def init_experiment_routes(runner, cfg):
    """Initialize route dependencies"""
    global experiment_runner, config
    experiment_runner = runner
    config = cfg


@experiment_bp.route('/regime', methods=['GET'])
def get_regime_analysis():
    """GET /api/experiments/regime - REAL regime analysis results"""
    try:
        results_dir = os.path.join(config.BASE_DIR, 'results')
        results_file = os.path.join(results_dir, 'exp3_regime_analysis.json')
        
        if not os.path.exists(results_file):
            return jsonify({
                'status': 'error',
                'message': 'Experiment 3 not run yet. Execute run_experiments.py first.'
            }), 404
        
        with open(results_file, 'r') as f:
            results = json.load(f)
        
        return jsonify({
            'status': 'success',
            'results': results
        }), 200
        
    except Exception as e:
        logger.error(f"Error in get_regime_analysis: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@experiment_bp.route('/ablation', methods=['GET'])
def get_ablation_study():
    """GET /api/experiments/ablation - REAL ablation study results"""
    try:
        results_dir = os.path.join(config.BASE_DIR, 'results')
        results_file = os.path.join(results_dir, 'exp2_volatility_ablation.json')
        
        if not os.path.exists(results_file):
            return jsonify({
                'status': 'error',
                'message': 'Experiment 2 not run yet'
            }), 404
        
        with open(results_file, 'r') as f:
            results = json.load(f)
        
        return jsonify({
            'status': 'success',
            'results': results
        }), 200
        
    except Exception as e:
        logger.error(f"Error in get_ablation_study: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500


@experiment_bp.route('/static-vs-adaptive', methods=['GET'])
def get_static_vs_adaptive():
    """GET /api/experiments/static-vs-adaptive - REAL comparison"""
    try:
        results_dir = os.path.join(config.BASE_DIR, 'results')
        results_file = os.path.join(results_dir, 'exp1_static_vs_adaptive.json')
        
        if not os.path.exists(results_file):
            return jsonify({
                'status': 'error',
                'message': 'Experiment 1 not run yet'
            }), 404
        
        with open(results_file, 'r') as f:
            results = json.load(f)
        
        return jsonify({
            'status': 'success',
            'results': results
        }), 200
        
    except Exception as e:
        logger.error(f"Error in get_static_vs_adaptive: {e}")
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500