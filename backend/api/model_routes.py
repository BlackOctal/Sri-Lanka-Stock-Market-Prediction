"""
Model API Routes - UPDATED WITH ADAPTIVE SUPPORT
=================================================
Handles predictions from both static (M1-M3) and adaptive (M4-M6) models.
Also accepts live CSE price data for real-time next-day prediction.

Endpoints:
  GET  /api/models/comparison          → All 6 model metrics
  GET  /api/models/adaptive-results    → Year-by-year adaptive metrics
  GET  /api/models/list                → List trained models
  POST /api/models/predict             → Predict with static model
  POST /api/models/predict-live        → Predict using live CSE price + history
  GET  /api/models/best                → Get best model info
"""

from flask import jsonify, request
from . import model_bp
import pandas as pd
import numpy as np
import json
import os
import logging
import joblib

logger = logging.getLogger(__name__)

# Dependencies injected from app.py
model_registry = None
feature_engineer = None
data_loader = None
config = None


def init_model_routes(registry, engineer, loader, cfg):
    global model_registry, feature_engineer, data_loader, config
    model_registry = registry
    feature_engineer = engineer
    data_loader = loader
    config = cfg


# ─────────────────────────────────────────────────────────────────────────────
# GET /api/models/comparison
# ─────────────────────────────────────────────────────────────────────────────
@model_bp.route('/comparison', methods=['GET'])
def get_model_comparison():
    """Return all 6 model metrics (static + adaptive if trained)."""
    try:
        results_dir = os.path.join(config.BASE_DIR, 'results')
        comparison_file = os.path.join(results_dir, 'model_comparison.json')

        if not os.path.exists(comparison_file):
            return jsonify({
                'status': 'error',
                'message': 'Models not trained yet. Run train_all_models.py first.'
            }), 404

        with open(comparison_file) as f:
            comparison = json.load(f)

        return jsonify({'status': 'success', 'comparison': comparison}), 200

    except Exception as e:
        logger.error(f"get_model_comparison error: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500


# ─────────────────────────────────────────────────────────────────────────────
# GET /api/models/adaptive-results
# ─────────────────────────────────────────────────────────────────────────────
@model_bp.route('/adaptive-results', methods=['GET'])
def get_adaptive_results():
    """Return year-by-year adaptive training metrics."""
    try:
        results_file = os.path.join(config.BASE_DIR, 'results', 'adaptive_results.json')

        if not os.path.exists(results_file):
            return jsonify({
                'status': 'error',
                'message': 'Adaptive models not trained yet. Run train_adaptive_models.py.'
            }), 404

        with open(results_file) as f:
            results = json.load(f)

        return jsonify({'status': 'success', 'results': results}), 200

    except Exception as e:
        logger.error(f"get_adaptive_results error: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500


# ─────────────────────────────────────────────────────────────────────────────
# GET /api/models/best
# ─────────────────────────────────────────────────────────────────────────────
@model_bp.route('/best', methods=['GET'])
def get_best_model():
    """Return the best model (highest F1 across all 6 models)."""
    try:
        comparison_file = os.path.join(config.BASE_DIR, 'results', 'model_comparison.json')

        if not os.path.exists(comparison_file):
            return jsonify({'status': 'error', 'message': 'Models not trained yet.'}), 404

        with open(comparison_file) as f:
            comparison = json.load(f)

        all_models = comparison.get('static_models', []) + comparison.get('adaptive_models', [])

        if not all_models:
            return jsonify({'status': 'error', 'message': 'No model data found.'}), 404

        best = max(all_models, key=lambda m: m.get('f1_score', 0))

        return jsonify({
            'status': 'success',
            'best_model': best,
            'message': f"Best model: {best['model']} (F1={best['f1_score']:.4f})"
        }), 200

    except Exception as e:
        logger.error(f"get_best_model error: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500


# ─────────────────────────────────────────────────────────────────────────────
# GET /api/models/list
# ─────────────────────────────────────────────────────────────────────────────
@model_bp.route('/list', methods=['GET'])
def list_models():
    """List all trained models with their metrics."""
    try:
        comparison_file = os.path.join(config.BASE_DIR, 'results', 'model_comparison.json')

        if not os.path.exists(comparison_file):
            return jsonify({'status': 'error', 'message': 'Models not trained yet.'}), 404

        with open(comparison_file) as f:
            comparison = json.load(f)

        return jsonify({
            'status': 'success',
            'models': {
                'static':   comparison.get('static_models', []),
                'adaptive': comparison.get('adaptive_models', []),
            }
        }), 200

    except Exception as e:
        logger.error(f"list_models error: {e}")
        return jsonify({'status': 'error', 'message': str(e)}), 500


# ─────────────────────────────────────────────────────────────────────────────
# POST /api/models/predict
# ─────────────────────────────────────────────────────────────────────────────
@model_bp.route('/predict', methods=['POST'])
def predict():
    """
    Predict next-day direction using a trained model.

    Body (JSON):
    {
        "ticker":      "JKH.N0000",
        "model_id":    "M5",           // M1-M6
        "recent_data": [               // at least 30 rows of OHLCV
            {
                "Date": "2024-01-01",
                "Open": 145.0, "High": 148.0, "Low": 143.0,
                "Close": 146.0, "ShareVolume": 50000, "Turnover": 7300000,
                "TradeVolume": 120, "High": 148.0, "Low": 143.0
            },
            ...
        ]
    }

    Response:
    {
        "signal":          "BUY" | "SELL",
        "confidence":      0.67,
        "probability_buy": 0.67,
        "probability_sell":0.33,
        "model_used":      "M5",
        ...
    }
    """
    try:
        data = request.get_json()
        if not data:
            return jsonify({'status': 'error', 'message': 'No JSON body provided.'}), 400

        ticker      = data.get('ticker')
        model_id    = data.get('model_id', 'M3')   # default to best static
        recent_data = data.get('recent_data')

        if not ticker or not recent_data:
            return jsonify({'status': 'error', 'message': 'ticker and recent_data are required.'}), 400

        if len(recent_data) < 30:
            return jsonify({
                'status': 'error',
                'message': f'Need at least 30 rows of historical data, got {len(recent_data)}.'
            }), 400

        # ── Build DataFrame ──────────────────────────────────────────────
        df = pd.DataFrame(recent_data)
        df['Ticker'] = ticker

        # Ensure required columns exist
        for col in ['TradeVolume', 'ShareVolume', 'Turnover']:
            if col not in df.columns:
                df[col] = 0

        df['Date'] = pd.to_datetime(df['Date'])

        # ── Feature engineering ──────────────────────────────────────────
        df_feat = feature_engineer.engineer_all_features(df)

        # Load feature columns
        feature_file = os.path.join(config.BASE_DIR, 'results', 'feature_columns.json')
        with open(feature_file) as f:
            feature_cols = json.load(f)['features']

        latest = df_feat.iloc[-1]
        X = pd.DataFrame([latest[feature_cols].values], columns=feature_cols)
        X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

        # ── Load model ───────────────────────────────────────────────────
        model_obj, year = _load_model(model_id, df['Date'].max())

        if model_obj is None:
            return jsonify({
                'status': 'error',
                'message': f'Model {model_id} not found. Train it first.'
            }), 404

        # ── Predict ──────────────────────────────────────────────────────
        pred  = model_obj.predict(X)[0]
        proba = model_obj.predict_proba(X)[0]

        return jsonify({
            'status': 'success',
            'prediction': {
                'ticker':          ticker,
                'signal':          'BUY' if pred == 1 else 'SELL',
                'prediction_class': int(pred),
                'confidence':      float(proba[1]),
                'probability_buy': float(proba[1]),
                'probability_sell':float(proba[0]),
                'model_used':      model_id,
                'year_model':      year,
                'timestamp':       pd.Timestamp.now().isoformat(),
            }
        }), 200

    except Exception as e:
        logger.error(f"predict error: {e}", exc_info=True)
        return jsonify({'status': 'error', 'message': str(e)}), 500


# ─────────────────────────────────────────────────────────────────────────────
# POST /api/models/predict-live
# ─────────────────────────────────────────────────────────────────────────────
@model_bp.route('/predict-live', methods=['POST'])
def predict_live():
    """
    Predict next-day direction using the LIVE CSE price injected into
    the historical feature window.

    This endpoint:
    1. Loads the last N rows from the processed dataset for the ticker.
    2. Replaces the last row's Close/High/Low/Open with the live price.
    3. Re-engineers features and predicts.

    Body (JSON):
    {
        "ticker":     "JKH.N0000",
        "model_id":   "M5",          // optional; defaults to best model
        "live_price": 152.50         // today's live price from CSE scraper
    }
    """
    try:
        data = request.get_json()
        if not data:
            return jsonify({'status': 'error', 'message': 'No JSON body.'}), 400

        ticker     = data.get('ticker')
        model_id   = data.get('model_id')
        live_price = data.get('live_price')

        if not ticker or live_price is None:
            return jsonify({'status': 'error', 'message': 'ticker and live_price required.'}), 400

        live_price = float(live_price)

        # ── Auto-select best model if not specified ───────────────────────
        if not model_id:
            model_id = _get_best_model_id()

        # ── Load historical data for this ticker ──────────────────────────
        processed_file = os.path.join(
            config.PROCESSED_DATA_DIR, 'features_engineered.csv'
        )
        if not os.path.exists(processed_file):
            return jsonify({
                'status': 'error',
                'message': 'Processed data not found. Run training first.'
            }), 404

        df_all = pd.read_csv(processed_file, parse_dates=['Date'])
        ticker_df = df_all[df_all['Ticker'] == ticker].sort_values('Date').tail(60).copy()

        if len(ticker_df) < 30:
            return jsonify({
                'status': 'error',
                'message': f'Not enough historical data for {ticker} in processed dataset.'
            }), 400

        # ── Inject live price as the "latest" row ─────────────────────────
        # Create a synthetic row for today using live_price
        last_row = ticker_df.iloc[-1].copy()
        today_row = last_row.copy()
        today_row['Date']   = pd.Timestamp.today().normalize()
        today_row['Open']   = last_row['Close']   # prev close as open
        today_row['Close']  = live_price
        today_row['High']   = max(live_price, last_row['Close'])
        today_row['Low']    = min(live_price, last_row['Close'])

        # Append and re-engineer features for the full window
        raw_cols = ['Ticker','Date','Open','High','Low','Close',
                    'TradeVolume','ShareVolume','Turnover','CompanyID']
        existing_raw_cols = [c for c in raw_cols if c in ticker_df.columns]

        ticker_raw = ticker_df[existing_raw_cols].copy()
        today_raw  = pd.DataFrame([today_row[existing_raw_cols]])

        combined = pd.concat([ticker_raw, today_raw], ignore_index=True)
        combined_feat = feature_engineer.engineer_all_features(combined)

        # Load feature columns
        feature_file = os.path.join(config.BASE_DIR, 'results', 'feature_columns.json')
        with open(feature_file) as f:
            feature_cols = json.load(f)['features']

        latest = combined_feat.iloc[-1]
        X = pd.DataFrame([latest[feature_cols].values], columns=feature_cols)
        X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

        # ── Load model ────────────────────────────────────────────────────
        model_obj, year = _load_model(model_id, pd.Timestamp.today())

        if model_obj is None:
            return jsonify({
                'status': 'error',
                'message': f'Model {model_id} not trained yet.'
            }), 404

        # ── Predict ───────────────────────────────────────────────────────
        pred  = model_obj.predict(X)[0]
        proba = model_obj.predict_proba(X)[0]

        return jsonify({
            'status': 'success',
            'prediction': {
                'ticker':            ticker,
                'live_price_used':   live_price,
                'signal':            'BUY' if pred == 1 else 'SELL',
                'prediction_class':  int(pred),
                'confidence':        float(proba[1]),
                'probability_buy':   float(proba[1]),
                'probability_sell':  float(proba[0]),
                'model_used':        model_id,
                'year_model':        year,
                'interpretation':    (
                    f"Tomorrow {ticker} is likely to go {'UP ↑' if pred == 1 else 'DOWN ↓'} "
                    f"with {proba[1]*100:.1f}% confidence."
                ),
                'timestamp': pd.Timestamp.now().isoformat(),
            }
        }), 200

    except Exception as e:
        logger.error(f"predict_live error: {e}", exc_info=True)
        return jsonify({'status': 'error', 'message': str(e)}), 500


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_model(model_id: str, reference_date: pd.Timestamp):
    """
    Load a static or adaptive model.
    For adaptive models, picks the closest available year ≤ reference_date.year.
    Returns (model_object, year_used).
    """
    model_dir = config.MODEL_DIR

    if model_id in ('M1', 'M2', 'M3'):
        # Static model
        path = os.path.join(model_dir, 'static', f'{model_id.lower()}_model.pkl')
        if not os.path.exists(path):
            logger.error(f"Static model not found: {path}")
            return None, None
        data = joblib.load(path)
        return data['model'], 'static'

    elif model_id in ('M4', 'M5', 'M6'):
        # Adaptive: find best available year ≤ today
        adaptive_dir = os.path.join(model_dir, 'adaptive')
        target_year  = reference_date.year

        # Find all saved years for this model
        available_years = []
        for fname in os.listdir(adaptive_dir) if os.path.isdir(adaptive_dir) else []:
            if fname.startswith(model_id.lower()) and fname.endswith('_model.pkl'):
                parts = fname.replace('_model.pkl', '').split('_')
                try:
                    yr = int(parts[-1])
                    available_years.append(yr)
                except ValueError:
                    pass

        if not available_years:
            logger.error(f"No adaptive models found for {model_id}")
            return None, None

        # Use the most recent year ≤ target_year
        valid_years = [y for y in available_years if y <= target_year]
        use_year    = max(valid_years) if valid_years else max(available_years)

        path = os.path.join(adaptive_dir, f'{model_id.lower()}_{use_year}_model.pkl')
        data = joblib.load(path)
        return data['model'], use_year

    else:
        logger.error(f"Unknown model_id: {model_id}")
        return None, None


def _get_best_model_id() -> str:
    """Return model_id of the overall best F1 model from comparison JSON."""
    try:
        comparison_file = os.path.join(config.BASE_DIR, 'results', 'model_comparison.json')
        with open(comparison_file) as f:
            comparison = json.load(f)

        all_models = (
            comparison.get('static_models', []) +
            comparison.get('adaptive_models', [])
        )
        if not all_models:
            return 'M3'  # fallback

        best = max(all_models, key=lambda m: m.get('f1_score', 0))
        return best.get('model_id', 'M3')

    except Exception:
        return 'M3'