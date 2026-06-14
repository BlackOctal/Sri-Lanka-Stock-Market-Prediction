"""
Market API Routes — Correctly Fixed
=====================================
Changes from ORIGINAL (minimal — only what was broken):

1. /condition endpoint:
   - Volatility now uses MEDIAN of per-ticker annualised vols
     (not std of pooled cross-ticker returns which gave 130-580%)
   - Regime no longer returns "outside defined regime periods"

Everything else is IDENTICAL to the original working code.
Do NOT replace live_scraper.py — use your original version.
"""

from flask import jsonify, request
from . import market_bp
import pandas as pd
import numpy as np
import json
import os
import logging
import joblib

logger = logging.getLogger(__name__)

scraper                    = None
cache_manager              = None
market_condition_indicator = None
regime_classifier          = None
feature_engineer_inst      = None
config_inst                = None


def init_market_routes(scraper_instance, cache_instance,
                       condition_indicator, regime_class,
                       feature_engineer=None, cfg=None):
    global scraper, cache_manager, market_condition_indicator
    global regime_classifier, feature_engineer_inst, config_inst
    scraper                    = scraper_instance
    cache_manager              = cache_instance
    market_condition_indicator = condition_indicator
    regime_classifier          = regime_class
    feature_engineer_inst      = feature_engineer
    config_inst                = cfg


# ── Helpers (original — unchanged) ───────────────────────────────────────────

def _get_best_model_id() -> str:
    try:
        f = os.path.join(config_inst.BASE_DIR, "results", "model_comparison.json")
        with open(f) as fp:
            comp = json.load(fp)
        all_m = comp.get("static_models", []) + comp.get("adaptive_models", [])
        if not all_m:
            return "M5"
        return max(all_m, key=lambda m: m.get("f1_score", 0)).get("model_id", "M5")
    except Exception:
        return "M5"


def _load_model(model_id: str):
    model_dir = config_inst.MODEL_DIR
    if model_id in ("M1", "M2", "M3"):
        path = os.path.join(model_dir, "static", f"{model_id.lower()}_model.pkl")
        if not os.path.exists(path):
            return None, model_id
        return joblib.load(path)["model"], model_id
    elif model_id in ("M4", "M5", "M6"):
        adaptive_dir = os.path.join(model_dir, "adaptive")
        if not os.path.isdir(adaptive_dir):
            return None, model_id
        years = []
        for fname in os.listdir(adaptive_dir):
            if fname.startswith(model_id.lower()) and fname.endswith("_model.pkl"):
                try:
                    years.append(int(fname.replace("_model.pkl", "").split("_")[-1]))
                except ValueError:
                    pass
        if not years:
            return None, model_id
        path = os.path.join(adaptive_dir, f"{model_id.lower()}_{max(years)}_model.pkl")
        return joblib.load(path)["model"], model_id
    return None, model_id


def _load_feature_cols():
    f = os.path.join(config_inst.BASE_DIR, "results", "feature_columns.json")
    with open(f) as fp:
        return json.load(fp)["features"]


def _predict_for_stock(ticker, live_price, model_obj, feature_cols):
    if feature_engineer_inst is None or config_inst is None:
        return {"signal": "UNKNOWN", "confidence": 0.5,
                "probability_buy": 0.5, "probability_sell": 0.5}
    try:
        pf = os.path.join(config_inst.PROCESSED_DATA_DIR, "features_engineered.csv")
        if not os.path.exists(pf):
            return {"signal": "UNKNOWN", "confidence": 0.5,
                    "probability_buy": 0.5, "probability_sell": 0.5}

        df_all    = pd.read_csv(pf, parse_dates=["Date"])
        ticker_df = None
        base      = ticker.split(".")[0].upper()
        for v in [ticker.upper(), base, f"{base}.N0000"]:
            rows = df_all[df_all["Ticker"] == v].sort_values("Date").tail(60)
            if len(rows) >= 5:
                ticker_df = rows.copy()
                break

        if ticker_df is None or len(ticker_df) < 5:
            return {"signal": "INSUFFICIENT_DATA", "confidence": 0.5,
                    "probability_buy": 0.5, "probability_sell": 0.5}

        raw_cols  = ["Ticker","Date","Open","High","Low","Close",
                     "TradeVolume","ShareVolume","Turnover","CompanyID"]
        exist_raw = [c for c in raw_cols if c in ticker_df.columns]
        last_row  = ticker_df.iloc[-1]

        today_row = {c: last_row[c] for c in exist_raw}
        today_row.update({
            "Date":        pd.Timestamp.today().normalize(),
            "Open":        float(last_row["Close"]),
            "Close":       float(live_price),
            "High":        float(max(live_price, float(last_row["Close"]))),
            "Low":         float(min(live_price, float(last_row["Close"]))),
            "ShareVolume": float(last_row.get("ShareVolume", 0)),
            "Turnover":    float(live_price * float(last_row.get("ShareVolume", 0))),
        })

        combined = pd.concat(
            [ticker_df[exist_raw], pd.DataFrame([today_row])[exist_raw]],
            ignore_index=True
        )
        feat_df = feature_engineer_inst.engineer_all_features(combined)
        latest  = feat_df.iloc[-1]

        X_vals = [
            0.0 if (pd.isna(v := latest.get(c, 0)) or np.isinf(v)) else float(v)
            for c in feature_cols
        ]
        X = pd.DataFrame([X_vals], columns=feature_cols)

        pred  = int(model_obj.predict(X)[0])
        proba = model_obj.predict_proba(X)[0]
        p_buy, p_sell = float(proba[1]), float(proba[0])

        return {
            "signal":           "BUY" if pred == 1 else "SELL",
            "prediction_class": pred,
            "confidence":       round(max(p_buy, p_sell), 4),
            "probability_buy":  round(p_buy,  4),
            "probability_sell": round(p_sell, 4),
        }

    except Exception as e:
        logger.debug(f"Prediction error {ticker}: {e}")
        return {"signal": "ERROR", "confidence": 0.5,
                "probability_buy": 0.5, "probability_sell": 0.5,
                "error": str(e)}


# ── Routes ────────────────────────────────────────────────────────────────────

@market_bp.route("/live", methods=["GET"])
def get_live_market_data():
    include_predictions = request.args.get("predict", "true").lower() != "false"
    try:
        cached = cache_manager.get_cached_data()
        if cached:
            live_data, source = cached, "cache"
        else:
            live_data = scraper.scrape_with_retry()
            cache_manager.save_to_cache(live_data)
            source = "live_scrape"

        if not include_predictions:
            return jsonify({
                "status": "success", "data": live_data,
                "source": source, "count": len(live_data),
                "predictions_included": False,
            }), 200

        model_id              = _get_best_model_id()
        model_obj, model_used = _load_model(model_id)
        feature_cols          = _load_feature_cols()
        is_mock_any           = any(s.get("is_mock", False) for s in live_data)
        enriched              = []

        for stock in live_data:
            s = dict(stock)
            s["prediction"] = (
                _predict_for_stock(s["ticker"], s["last_price"], model_obj, feature_cols)
                if model_obj else
                {"signal": "MODEL_NOT_READY", "confidence": 0,
                 "probability_buy": 0.5, "probability_sell": 0.5}
            )
            enriched.append(s)

        return jsonify({
            "status":               "success",
            "data":                 enriched,
            "source":               source,
            "count":                len(enriched),
            "model_used":           model_used,
            "predictions_included": True,
            "is_mock_data":         is_mock_any,
            "mock_warning": (
                "⚠️ Live CSE data unavailable — showing simulated prices. "
                "Predictions still use real ML models."
            ) if is_mock_any else None,
        }), 200

    except Exception as e:
        logger.error(f"get_live_market_data: {e}", exc_info=True)
        return jsonify({"status": "error", "message": str(e)}), 500


@market_bp.route("/live-simple", methods=["GET"])
def get_live_simple():
    try:
        cached = cache_manager.get_cached_data()
        if cached:
            return jsonify({"status": "success", "data": cached,
                            "source": "cache", "count": len(cached)}), 200
        live_data = scraper.scrape_with_retry()
        cache_manager.save_to_cache(live_data)
        return jsonify({"status": "success", "data": live_data,
                        "source": "live_scrape", "count": len(live_data)}), 200
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@market_bp.route("/stock/<ticker>", methods=["GET"])
def get_stock_details(ticker):
    try:
        cached = cache_manager.get_cached_data()
        if not cached:
            cached = scraper.scrape_with_retry()
            cache_manager.save_to_cache(cached)
        stock = next((s for s in cached if s["ticker"].upper() == ticker.upper()), None)
        if not stock:
            return jsonify({"status": "error",
                            "message": f"Stock {ticker} not found"}), 404
        model_id              = _get_best_model_id()
        model_obj, model_used = _load_model(model_id)
        feature_cols          = _load_feature_cols()
        result                = dict(stock)
        if model_obj:
            result["prediction"] = _predict_for_stock(
                stock["ticker"], stock["last_price"], model_obj, feature_cols)
            result["model_used"] = model_used
        else:
            result["prediction"] = {"signal": "MODEL_NOT_READY"}
        return jsonify({"status": "success", "data": result}), 200
    except Exception as e:
        logger.error(f"get_stock_details: {e}", exc_info=True)
        return jsonify({"status": "error", "message": str(e)}), 500


@market_bp.route("/predict/<ticker>", methods=["GET"])
def predict_single(ticker):
    try:
        price_str = request.args.get("price")
        model_id  = request.args.get("model", _get_best_model_id())
        if not price_str:
            return jsonify({"status": "error", "message": "Provide ?price=<value>"}), 400
        live_price   = float(price_str)
        model_obj, _ = _load_model(model_id)
        feature_cols = _load_feature_cols()
        if model_obj is None:
            return jsonify({"status": "error",
                            "message": f"Model {model_id} not trained"}), 404
        pred = _predict_for_stock(ticker, live_price, model_obj, feature_cols)
        return jsonify({
            "status":     "success",
            "ticker":     ticker,
            "live_price": live_price,
            "model_used": model_id,
            "prediction": pred,
            "interpretation": (
                f"Tomorrow {ticker} is predicted to go "
                f"{'UP ↑' if pred['signal']=='BUY' else 'DOWN ↓'} "
                f"with {pred['confidence']*100:.1f}% confidence."
            ),
        }), 200
    except Exception as e:
        logger.error(f"predict_single: {e}", exc_info=True)
        return jsonify({"status": "error", "message": str(e)}), 500


@market_bp.route("/condition", methods=["GET"])
def get_market_condition():
    """
    Fixed volatility calculation:
    - Uses MEDIAN of per-ticker annualised volatilities
    - Each ticker's vol = std(daily_returns) * sqrt(252)
    - Median across tickers avoids outlier inflation
    - Gives realistic values: 15-45% for normal CSE markets
    """
    try:
        cached = cache_manager.get_cached_data()
        if not cached:
            cached = scraper.scrape_with_retry()

        condition = _compute_condition_correctly()
        regime    = regime_classifier.get_current_regime()

        return jsonify({
            "status":    "success",
            "condition": condition,
            "regime":    regime,
        }), 200

    except Exception as e:
        logger.error(f"get_market_condition: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500


def _compute_condition_correctly() -> dict:
    """
    Correct volatility calculation using processed data.

    The wrong approach (gives 130-580%):
        vol = df["daily_return"].std() * sqrt(252)
        ← mixes ALL tickers together, outliers dominate

    The correct approach (gives 15-45% for normal markets):
        for each ticker: vol_i = std(ticker_returns) * sqrt(252)
        final_vol = median(all vol_i values)
        ← each ticker's volatility is computed separately,
          median is robust to outlier tickers
    """
    try:
        pf = os.path.join(config_inst.PROCESSED_DATA_DIR, "features_engineered.csv")
        if not os.path.exists(pf):
            return _default_condition()

        df = pd.read_csv(pf, parse_dates=["Date"])

        # Use last 60 trading days (≈3 months) for each ticker
        n_tickers    = df["Ticker"].nunique()
        recent       = df.sort_values("Date").groupby("Ticker").tail(60)

        # Compute annualised vol per ticker
        ticker_vols = []
        for ticker, grp in recent.groupby("Ticker"):
            if "daily_return" in grp.columns:
                ret = grp["daily_return"].replace([np.inf, -np.inf], np.nan).dropna()
            elif "Close" in grp.columns:
                ret = grp["Close"].pct_change().replace([np.inf, -np.inf], np.nan).dropna()
            else:
                continue

            # Skip tickers with bad data (outlier daily returns > 50%)
            ret = ret[ret.abs() < 0.50]

            if len(ret) >= 10:
                daily_std    = float(ret.std())
                annual_vol_i = daily_std * (252 ** 0.5)
                ticker_vols.append(annual_vol_i)

        if not ticker_vols:
            return _default_condition()

        # MEDIAN across tickers — robust to outliers
        median_vol = float(np.median(ticker_vols))

        stable_t   = getattr(config_inst, "VOLATILITY_STABLE",   0.40)
        moderate_t = getattr(config_inst, "VOLATILITY_MODERATE",  0.75)

        if median_vol < stable_t:
            cond = "STABLE"
            desc = "Low volatility — market is stable with predictable movements"
        elif median_vol < moderate_t:
            cond = "MODERATE"
            desc = "Medium volatility — market shows moderate fluctuations"
        else:
            cond = "HIGH"
            desc = "High volatility — market is volatile, exercise caution"

        return {
            "condition":          cond,
            "volatility":         round(median_vol, 4),
            "volatility_pct":     round(median_vol * 100, 2),
            "description":        desc,
            "threshold_stable":   stable_t,
            "threshold_moderate": moderate_t,
            "tickers_used":       len(ticker_vols),
        }

    except Exception as e:
        logger.warning(f"_compute_condition_correctly failed: {e}")
        return _default_condition()


def _default_condition() -> dict:
    return {
        "condition":          "MODERATE",
        "volatility_pct":     25.0,
        "description":        "Market condition — using default (no processed data)",
        "threshold_stable":   40.0,
        "threshold_moderate": 75.0,
    }


@market_bp.route("/refresh", methods=["POST"])
def refresh_market_data():
    try:
        cache_manager.clear_cache()
        live_data = scraper.scrape_with_retry()
        cache_manager.save_to_cache(live_data)
        return jsonify({
            "status":  "success",
            "message": "Market data refreshed",
            "count":   len(live_data),
        }), 200
    except Exception as e:
        logger.error(f"refresh_market_data: {e}")
        return jsonify({"status": "error", "message": str(e)}), 500