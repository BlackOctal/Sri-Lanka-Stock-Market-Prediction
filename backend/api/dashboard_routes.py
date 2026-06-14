"""
api/dashboard_routes.py — Fixed for boosted models
====================================================
Root cause of prediction error:
  boost_accuracy.py trained models on 9 engineered features
  (ret_z, ret_5d_z, fwd_sign_10d_lag5 etc.) but those features
  do NOT exist in features_engineered.csv.

  The old _build_feature_row_from_history() called
  feature_engineer.engineer_all_features() which builds the
  32 base features — completely different set.

Fix strategy:
  1. When loading a model, also load its saved feature_names list.
  2. If those features don't exist in the processed CSV, build them
     on-the-fly from raw price data using the same logic as
     boost_accuracy.py (z-score norm, multi-horizon returns etc.)
  3. Fall back gracefully if live price only is available.
  4. Always ensure X has exactly the features the model expects.
"""

import os
import sys
import json
import logging
import random
from datetime import datetime, date, timedelta

from flask import Blueprint, jsonify, request
import pandas as pd
import numpy as np
import joblib

logger = logging.getLogger(__name__)

dashboard_bp = Blueprint("dashboard", __name__)

_cfg              = None
_feature_engineer = None


def init_dashboard_routes(cfg, feature_engineer=None):
    global _cfg, _feature_engineer
    _cfg              = cfg
    _feature_engineer = feature_engineer


# ─────────────────────────────────────────────────────────────────────────────
# Build boosted features from raw price history
# (mirrors the logic in boost_accuracy.py / build_features())
# ─────────────────────────────────────────────────────────────────────────────

def _build_boosted_features(ticker_rows: pd.DataFrame, live_price: float,
                             target_date: str) -> pd.DataFrame:
    """
    Build the 9 boosted features from raw price history.
    Called when the loaded model has features like ret_z, ret_5d_z etc.
    """
    g = ticker_rows.tail(120).copy().sort_values("Date")

    # Append synthetic today row
    last = g.iloc[-1]
    today_row = last.copy()
    today_row["Date"]        = pd.Timestamp(target_date)
    today_row["Close"]       = float(live_price)
    today_row["Open"]        = float(last["Close"])
    today_row["High"]        = float(max(live_price, float(last["Close"])))
    today_row["Low"]         = float(min(live_price, float(last["Close"])))
    today_row["ShareVolume"] = float(last.get("ShareVolume", 0))

    g = pd.concat([g, pd.DataFrame([today_row])], ignore_index=True)

    c   = g["Close"]
    vol = g["ShareVolume"] if "ShareVolume" in g.columns else pd.Series(np.ones(len(g)))
    ret = c.pct_change()

    feats = {}

    # 1. Per-ticker return z-score
    ret_mean60 = ret.rolling(60, min_periods=10).mean()
    ret_std60  = ret.rolling(60, min_periods=10).std().replace(0, 1e-10)
    feats["ret_z"]    = float((ret - ret_mean60).iloc[-1] / ret_std60.iloc[-1])
    feats["ret_z2"]   = float(feats["ret_z"] ** 2)
    feats["ret_sign"] = float(np.sign(ret.iloc[-1]) if not np.isnan(ret.iloc[-1]) else 0)

    # 2. Multi-horizon returns
    for p in [1, 3, 5, 10, 20]:
        feats[f"ret_{p}d"] = float(c.pct_change(p).iloc[-1]) if len(c) > p else 0.0

    # 3. Normalised multi-horizon
    for p in [3, 5, 10]:
        r_p    = c.pct_change(p)
        rmean  = r_p.rolling(60, min_periods=10).mean()
        rstd   = r_p.rolling(60, min_periods=10).std().replace(0, 1e-10)
        feats[f"ret_{p}d_z"] = float((r_p - rmean).iloc[-1] / rstd.iloc[-1])

    # 4. Trend confirmation
    ma5   = c.rolling(5,  min_periods=1).mean()
    ma20  = c.rolling(20, min_periods=1).mean()
    ma50  = c.rolling(50, min_periods=10).mean()
    ema5  = c.ewm(span=5,  adjust=False).mean()
    ema20 = c.ewm(span=20, adjust=False).mean()
    feats["bull_confirm"]  = float(int(c.iloc[-1]>ma5.iloc[-1]) + int(c.iloc[-1]>ma20.iloc[-1]) + int(c.iloc[-1]>ma50.iloc[-1]))
    feats["ma5_ratio"]     = float((ma5.iloc[-1]  / max(ma20.iloc[-1], 1e-10)) - 1)
    feats["ma20_ratio"]    = float((ma20.iloc[-1] / max(ma50.iloc[-1], 1e-10)) - 1)
    feats["ema_ratio"]     = float((ema5.iloc[-1] / max(ema20.iloc[-1], 1e-10)) - 1)
    feats["golden_cross"]  = float(int(ma5.iloc[-1] > ma20.iloc[-1] and ma5.iloc[-2] <= ma20.iloc[-2]) if len(ma5) > 2 else 0)
    std20 = c.rolling(20, min_periods=5).std().replace(0, 1e-10)
    feats["zscore20"]      = float((c.iloc[-1] - ma20.iloc[-1]) / std20.iloc[-1])
    feats["bb_width"]      = float(4 * std20.iloc[-1] / max(ma20.iloc[-1], 1e-10))
    feats["bb_pos"]        = float((c.iloc[-1] - (ma20.iloc[-1] - 2*std20.iloc[-1])) / max(4*std20.iloc[-1], 1e-10))
    feats["rank52w"]       = float(c.rolling(260, min_periods=30).rank(pct=True).iloc[-1]) if len(c) >= 30 else 0.5

    # 5. RSI
    delta = c.diff()
    gain  = delta.where(delta > 0, 0).rolling(14, min_periods=5).mean()
    loss  = (-delta.where(delta < 0, 0)).rolling(14, min_periods=5).mean()
    rsi   = 100 - (100 / (1 + gain / loss.replace(0, 1e-10)))
    feats["rsi"]      = float(rsi.iloc[-1])
    feats["rsi_norm"] = float((feats["rsi"] - 50) / 50)

    h = g["High"]  if "High"  in g.columns else c
    l = g["Low"]   if "Low"   in g.columns else c
    h14 = h.rolling(14, min_periods=5).max()
    l14 = l.rolling(14, min_periods=5).min()
    feats["stoch_k"]     = float((c.iloc[-1] - l14.iloc[-1]) / max(h14.iloc[-1] - l14.iloc[-1], 1e-10) * 100)
    feats["williams_r"]  = float((h14.iloc[-1] - c.iloc[-1]) / max(h14.iloc[-1] - l14.iloc[-1], 1e-10) * -100)

    # 6. MACD
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd  = ema12 - ema26
    sig   = macd.ewm(span=9, adjust=False).mean()
    feats["macd"]       = float(macd.iloc[-1] / max(c.iloc[-1], 1e-10))
    feats["macd_hist"]  = float((macd.iloc[-1] - sig.iloc[-1]) / max(c.iloc[-1], 1e-10))
    feats["macd_cross"] = float(int(macd.iloc[-1] > sig.iloc[-1] and macd.iloc[-2] <= sig.iloc[-2]) if len(macd) > 2 else 0)

    # 7. Volatility
    vol5  = ret.rolling(5,  min_periods=3).std()
    vol20 = ret.rolling(20, min_periods=10).std()
    vol60 = ret.rolling(60, min_periods=20).std()
    feats["vol_ratio_5_20"]  = float(vol5.iloc[-1]  / max(vol20.iloc[-1], 1e-10))
    feats["vol_ratio_20_60"] = float(vol20.iloc[-1] / max(vol60.iloc[-1], 1e-10))
    tr    = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    atr   = tr.rolling(14, min_periods=5).mean()
    feats["atr_pct"]    = float(atr.iloc[-1] / max(c.iloc[-1], 1e-10))
    feats["mom_accel"]  = float(c.pct_change(5).iloc[-1] - c.pct_change(5).shift(5).iloc[-1]) if len(c) > 10 else 0.0

    # 8. Volume
    avg_vol  = vol.rolling(20, min_periods=5).mean().replace(0, 1)
    vol_ma5  = vol.rolling(5,  min_periods=3).mean()
    vol_ma20 = vol.rolling(20, min_periods=5).mean()
    obv_dir  = np.where(c > c.shift(), 1, np.where(c < c.shift(), -1, 0))
    tp       = (h + l + c) / 3
    mf       = tp * vol
    pos_mf   = mf.where(tp > tp.shift(), 0).rolling(14, min_periods=5).sum()
    neg_mf   = mf.where(tp < tp.shift(), 0).rolling(14, min_periods=5).sum()
    feats["vol_surge"]         = float(vol.iloc[-1] / max(avg_vol.iloc[-1], 1e-10))
    feats["vol_trend"]         = float((vol_ma5.iloc[-1] / max(vol_ma20.iloc[-1], 1e-10)) - 1)
    feats["obv_trend"]         = float(pd.Series(obv_dir, index=g.index).rolling(10, min_periods=3).sum().iloc[-1])
    feats["mfi"]               = float(100 - (100 / (1 + pos_mf.iloc[-1] / max(neg_mf.iloc[-1], 1e-10))))
    feats["vol_price_diverge"] = float(np.sign(ret.iloc[-1]) != np.sign(vol.pct_change().iloc[-1]))
    feats["vol_x_vola"]        = float(feats["vol_surge"] * float(vol5.iloc[-1]))

    # 9. Streaks
    up_s = int(0); dn_s = int(0)
    for i in range(len(ret)-2, max(len(ret)-12, -1), -1):
        if i < 0: break
        r = ret.iloc[i]
        if r > 0: up_s += 1
        else: break
    for i in range(len(ret)-2, max(len(ret)-12, -1), -1):
        if i < 0: break
        r = ret.iloc[i]
        if r < 0: dn_s += 1
        else: break

    up_m = ret.where(ret > 0, np.nan).rolling(10, min_periods=3).mean()
    dn_m = ret.where(ret < 0, np.nan).abs().rolling(10, min_periods=3).mean()
    feats["up_streak"]   = float(min(up_s, 10))
    feats["down_streak"] = float(min(dn_s, 10))
    feats["ret_asym"]    = float(up_m.iloc[-1] / max(dn_m.iloc[-1], 1e-10))

    # 10. Cross-sectional rank (single stock — use 0.5 placeholder)
    feats["ticker_ret_rank"]    = 0.5

    # 11. Multi-horizon lag features
    feats["fwd_sign_3d_lag5"]   = float(int(ret.shift(5).rolling(3).mean().iloc[-1] > 0)) if len(ret) > 8 else 0.5
    feats["fwd_sign_10d_lag5"]  = float(int(ret.shift(5).rolling(10).mean().iloc[-1] > 0)) if len(ret) > 15 else 0.5
    feats["horizon_agree_lag5"] = float((feats["fwd_sign_3d_lag5"] + feats["fwd_sign_10d_lag5"]) / 2)

    return feats


# ─────────────────────────────────────────────────────────────────────────────
# Model loading — reads feature_names from the saved pkl
# ─────────────────────────────────────────────────────────────────────────────

def _load_best_model():
    """
    Load the best available model.
    Returns (model_object, model_id, feature_names, error_string)
    Prefers boosted models, falls back to original static models.
    """
    # Priority: boosted static > original static
    candidates = []

    boosted_dir = os.path.join(_cfg.MODEL_DIR, "boosted")
    if os.path.isdir(boosted_dir):
        for fname in ["static_RF.pkl", "static_XGBoost.pkl", "static_LightGBM.pkl"]:
            p = os.path.join(boosted_dir, fname)
            if os.path.exists(p):
                candidates.append((p, fname.replace(".pkl", "").replace("static_", "Boosted ")))

    static_dir = os.path.join(_cfg.MODEL_DIR, "static")
    for mid in ["m2", "m1", "m3"]:
        p = os.path.join(static_dir, f"{mid}_model.pkl")
        if os.path.exists(p):
            candidates.append((p, mid.upper()))

    if not candidates:
        return None, None, None, "No trained models found. Run train_all_models.py first."

    for path, model_id in candidates:
        try:
            data = joblib.load(path)
            if isinstance(data, dict):
                model        = data.get("model")
                feature_names = data.get("feature_names", [])
                model_name   = data.get("model_name", model_id)
            else:
                model         = data
                feature_names = []
                model_name    = model_id

            if model is not None:
                return model, model_id, feature_names, None
        except Exception as e:
            logger.warning(f"Could not load {path}: {e}")
            continue

    return None, None, None, "All model files failed to load."


def _load_feature_cols():
    """Load base feature columns from feature_columns.json."""
    path = os.path.join(_cfg.BASE_DIR, "results", "feature_columns.json")
    if not os.path.exists(path):
        return None, "feature_columns.json not found — run train_all_models.py"
    try:
        with open(path) as f:
            return json.load(f)["features"], None
    except Exception as e:
        return None, str(e)


def _load_processed_df():
    path = os.path.join(_cfg.PROCESSED_DATA_DIR, "features_engineered.csv")
    if not os.path.exists(path):
        return None, f"Processed data not found: {path}"
    try:
        return pd.read_csv(path, parse_dates=["Date"]), None
    except Exception as e:
        return None, str(e)


def _find_ticker_rows(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    base = ticker.split(".")[0].upper()
    for v in [ticker.upper(), base, f"{base}.N0000"]:
        rows = df[df["Ticker"] == v].sort_values("Date")
        if len(rows) >= 1:
            return rows
    return df.iloc[0:0]


def _compute_hist_vol(ticker_rows: pd.DataFrame) -> float:
    MAX_DAILY_VOL = 0.05
    DEFAULT_VOL   = 0.015
    try:
        close = ticker_rows["Close"].tail(60).replace([np.inf, -np.inf], np.nan).dropna()
        if len(close) < 5:
            return DEFAULT_VOL
        log_ret = np.log(close / close.shift(1)).dropna()
        log_ret = log_ret[log_ret.abs() < 0.50]
        if len(log_ret) < 5:
            return DEFAULT_VOL
        vol = float(log_ret.std())
        return min(vol, MAX_DAILY_VOL) if vol > 0 else DEFAULT_VOL
    except Exception:
        return DEFAULT_VOL


def _err(msg: str) -> dict:
    return {
        "signal": "ERROR", "confidence": 0,
        "probability_buy": 50, "probability_sell": 50,
        "error": msg, "interpretation": msg,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Core prediction logic — feature-set aware
# ─────────────────────────────────────────────────────────────────────────────

# Feature names that belong to the boosted set
BOOSTED_FEATURE_MARKERS = {
    "ret_z", "ret_z2", "ret_sign", "ret_3d_z", "ret_5d_z", "ret_10d_z",
    "bull_confirm", "zscore20", "bb_pos", "rank52w", "rsi_norm",
    "vol_ratio_20_60", "vol_price_diverge", "vol_x_vola",
    "ticker_ret_rank", "fwd_sign_3d_lag5", "fwd_sign_10d_lag5", "horizon_agree_lag5",
}


def _is_boosted_feature_set(feature_names: list) -> bool:
    """Return True if this model uses the boosted 9-feature set."""
    if not feature_names:
        return False
    return bool(set(feature_names) & BOOSTED_FEATURE_MARKERS)


def _build_X_for_model(model, feature_names, ticker_rows, live_price, target_date):
    """
    Build a feature DataFrame that exactly matches what the model expects.
    Handles both base-32-feature models and boosted-9-feature models.
    """
    if _is_boosted_feature_set(feature_names) or (
        feature_names and not any(f in ticker_rows.columns for f in feature_names[:3])
    ):
        # Boosted model — build engineered features from raw price data
        logger.info(f"Building boosted features for {len(feature_names)} model features")
        feat_dict = _build_boosted_features(ticker_rows, live_price, target_date)

        # Build row with exactly the model's expected features
        row = {}
        for f in feature_names:
            if f in feat_dict:
                v = feat_dict[f]
                row[f] = 0.0 if (v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v)))) else float(v)
            else:
                row[f] = 0.0

        return pd.DataFrame([row], columns=feature_names)

    else:
        # Original model — use feature_engineer to build base features
        if _feature_engineer is None or len(ticker_rows) < 10:
            # Minimal fallback
            row = {f: 0.0 for f in feature_names}
            if "rsi" in row: row["rsi"] = 50.0
            for f in feature_names:
                if "ma_" in f and "ratio" in f: row[f] = 1.0
            return pd.DataFrame([row], columns=feature_names)

        try:
            raw_cols  = ["Ticker", "Date", "Open", "High", "Low", "Close",
                         "TradeVolume", "ShareVolume", "Turnover", "CompanyID"]
            have_cols = [c for c in raw_cols if c in ticker_rows.columns]
            last_60   = ticker_rows.tail(60)[have_cols].copy()
            last_row  = ticker_rows.iloc[-1]

            today = {c: last_row.get(c, 0) for c in have_cols}
            today["Date"]        = pd.Timestamp(target_date)
            today["Close"]       = float(live_price)
            today["Open"]        = float(last_row.get("Close", live_price))
            today["High"]        = float(max(live_price, float(last_row.get("Close", live_price))))
            today["Low"]         = float(min(live_price, float(last_row.get("Close", live_price))))
            today["ShareVolume"] = float(last_row.get("ShareVolume", 0))
            today["Turnover"]    = float(live_price * float(last_row.get("ShareVolume", 0)))

            combined = pd.concat(
                [last_60, pd.DataFrame([today])[have_cols]],
                ignore_index=True
            )
            feat_df = _feature_engineer.engineer_all_features(combined)
            latest  = feat_df.iloc[-1]

            row = {}
            for f in feature_names:
                v = latest.get(f, 0)
                row[f] = 0.0 if (v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v)))) else float(v)

            return pd.DataFrame([row], columns=feature_names)

        except Exception as e:
            logger.warning(f"Feature engineering failed: {e}")
            row = {f: 0.0 for f in feature_names}
            return pd.DataFrame([row], columns=feature_names)


def _run_prediction(ticker: str, live_price: float, target_date: str) -> dict:
    """Main prediction pipeline — feature-set aware."""

    model_obj, model_id, feature_names, model_err = _load_best_model()
    if model_obj is None:
        return _err(f"No trained model: {model_err}")

    if not feature_names:
        # Try loading from feature_columns.json as fallback
        feature_names, feat_err = _load_feature_cols()
        if feature_names is None:
            return _err(f"Feature columns missing: {feat_err}")

    # Days ahead calculation
    try:
        target_dt  = datetime.strptime(target_date, "%Y-%m-%d").date()
        today_dt   = date.today()
        days_ahead = max(1, (target_dt - today_dt).days)
    except Exception:
        days_ahead = 1

    # Load historical data
    df, _        = _load_processed_df()
    ticker_rows  = _find_ticker_rows(df, ticker) if df is not None else pd.DataFrame()

    if len(ticker_rows) < 5:
        return _err(f"Insufficient history for {ticker} in processed data. "
                    f"Ensure train_all_models.py has been run.")

    # Build features matching the model's expected set
    try:
        X = _build_X_for_model(model_obj, feature_names, ticker_rows,
                                live_price, target_date)
    except Exception as e:
        return _err(f"Feature construction failed: {e}")

    # Predict
    try:
        pred  = int(model_obj.predict(X)[0])
        proba = model_obj.predict_proba(X)[0]
    except Exception as e:
        return _err(f"Model prediction failed: {e}")

    p_buy  = float(proba[1])
    p_sell = float(proba[0])

    # Confidence dampening for multi-day horizons
    is_long_horizon = days_ahead > 5
    effective_days  = min(days_ahead, 5)
    if effective_days > 1:
        decay    = 0.85 ** (effective_days - 1)
        p_buy_d  = 0.5 + (p_buy  - 0.5) * decay
        p_sell_d = 0.5 + (p_sell - 0.5) * decay
    else:
        p_buy_d, p_sell_d = p_buy, p_sell

    confidence  = round(max(p_buy_d, p_sell_d) * 100, 1)
    p_buy_show  = round(p_buy_d  * 100, 1)
    p_sell_show = round(p_sell_d * 100, 1)

    # Price estimate
    hist_vol        = _compute_hist_vol(ticker_rows)
    daily_change_pct = (p_buy - 0.5) * 2 * hist_vol * 100
    total_change_pct = daily_change_pct * effective_days
    predicted_price  = round(live_price * (1 + total_change_pct / 100), 2)

    direction = "UP ↑" if pred == 1 else "DOWN ↓"

    if days_ahead == 1:
        interp = (f"On {target_date}, {ticker} is predicted to go {direction} "
                  f"with {confidence}% confidence.")
    elif is_long_horizon:
        interp = (f"{days_ahead} days is beyond this model's reliable range "
                  f"(trained for next-day prediction). Direction: {direction} "
                  f"but treat confidence with caution.")
    else:
        interp = (f"For {target_date} ({days_ahead} days ahead), {ticker} is "
                  f"predicted to go {direction} with {confidence}% confidence.")

    return {
        "signal":           "BUY" if pred == 1 else "SELL",
        "prediction_class": pred,
        "confidence":       confidence,
        "probability_buy":  p_buy_show,
        "probability_sell": p_sell_show,
        "model_used":       model_id,
        "feature_count":    len(feature_names),
        "data_source":      f"boosted_{len(feature_names)}feat" if _is_boosted_feature_set(feature_names) else "base_features",
        "current_price":    round(live_price, 2),
        "predicted_price":  predicted_price,
        "price_change_pct": round(total_change_pct, 2),
        "days_ahead":       days_ahead,
        "is_long_horizon":  is_long_horizon,
        "interpretation":   interp,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Intraday simulation
# ─────────────────────────────────────────────────────────────────────────────

def _simulate_intraday(open_p, high_p, low_p, close_p, n=48):
    random.seed(int(open_p * 100) % 9999)
    prices   = [open_p]
    current  = open_p
    high_hit = low_hit = False
    step_min = 300 // n

    for i in range(1, n):
        progress = i / n
        drift    = (close_p - current) * 0.1
        if not high_hit and 0.2 < progress < 0.6 and random.random() < 0.12:
            current = high_p; high_hit = True
            prices.append(round(current, 2)); continue
        if not low_hit and 0.3 < progress < 0.7 and random.random() < 0.12:
            current = low_p; low_hit = True
            prices.append(round(current, 2)); continue
        noise   = random.gauss(0, (high_p - low_p) * 0.025)
        current = max(low_p * 0.99, min(high_p * 1.01, current + drift + noise))
        prices.append(round(current, 2))

    prices.append(round(close_p, 2))
    ticks = []
    for i, price in enumerate(prices):
        total_min = 9 * 60 + 30 + i * step_min
        ticks.append({
            "time":   f"{total_min//60:02d}:{total_min%60:02d}",
            "price":  price,
            "volume": random.randint(1000, 50000),
            "type":   "SIMULATED",
        })
    return ticks


def _get_fetcher():
    backend = _cfg.BASE_DIR
    if backend not in sys.path:
        sys.path.insert(0, backend)
    try:
        from scraping.cse_live_fetcher import CSELiveFetcher
        return CSELiveFetcher()
    except ImportError:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────

@dashboard_bp.route("/stocks", methods=["GET"])
def get_stocks():
    try:
        fetcher = _get_fetcher()
        stocks  = fetcher.get_all_stocks() if fetcher else []
        is_mock = len(stocks) == 0

        if is_mock:
            from scraping.live_scraper import LiveMarketScraper
            stocks  = LiveMarketScraper(_cfg).scrape_with_retry()
            is_mock = len(stocks) == 0

        return jsonify({
            "status":        "success",
            "count":         len(stocks),
            "is_mock":       is_mock,
            "mock_warning":  "Simulated prices — CSE live API unavailable." if is_mock else None,
            "market_status": stocks[0].get("market_status") if stocks else "UNKNOWN",
            "timestamp":     datetime.now().isoformat(),
            "data":          stocks,
        }), 200

    except Exception as e:
        logger.error(f"get_stocks: {e}", exc_info=True)
        return jsonify({"status": "error", "message": str(e)}), 500


@dashboard_bp.route("/stock/<ticker>", methods=["GET"])
def get_stock(ticker):
    try:
        fetcher = _get_fetcher()
        quote   = fetcher.get_stock_quote(ticker) if fetcher else None

        if not quote:
            from scraping.live_scraper import LiveMarketScraper
            all_s = LiveMarketScraper(_cfg).scrape_with_retry()
            quote = next((s for s in all_s if s["ticker"].upper() == ticker.upper()), None)

        if not quote:
            return jsonify({"status": "error", "message": f"Stock {ticker} not found"}), 404

        intraday = fetcher.get_intraday(ticker) if fetcher else []
        history  = []
        df, _    = _load_processed_df()
        if df is not None:
            rows    = _find_ticker_rows(df, ticker).tail(30)
            history = [
                {"date": r["Date"].strftime("%Y-%m-%d"),
                 "open": float(r["Open"]), "high": float(r["High"]),
                 "low":  float(r["Low"]),  "close": float(r["Close"]),
                 "volume": int(r.get("ShareVolume", 0))}
                for _, r in rows.iterrows()
            ]

        return jsonify({
            "status": "success", "quote": quote,
            "intraday": intraday, "history": history
        }), 200

    except Exception as e:
        logger.error(f"get_stock {ticker}: {e}", exc_info=True)
        return jsonify({"status": "error", "message": str(e)}), 500


@dashboard_bp.route("/intraday/<ticker>", methods=["GET"])
def get_intraday(ticker):
    try:
        trade_date = request.args.get("date", date.today().strftime("%Y-%m-%d"))
        fetcher    = _get_fetcher()
        ticks      = fetcher.get_intraday(ticker, trade_date) if fetcher else []

        if not ticks:
            df, _ = _load_processed_df()
            if df is not None:
                rows     = _find_ticker_rows(df, ticker)
                day_rows = rows[rows["Date"].dt.strftime("%Y-%m-%d") == trade_date]
                if len(day_rows):
                    r     = day_rows.iloc[0]
                    ticks = _simulate_intraday(float(r["Open"]), float(r["High"]),
                                               float(r["Low"]),  float(r["Close"]))
                else:
                    recent = rows.tail(1)
                    if len(recent):
                        c     = float(recent.iloc[0]["Close"])
                        ticks = _simulate_intraday(c, c*1.015, c*0.985, c)

        return jsonify({
            "status": "success", "ticker": ticker, "date": trade_date,
            "count": len(ticks), "ticks": ticks
        }), 200

    except Exception as e:
        logger.error(f"get_intraday {ticker}: {e}", exc_info=True)
        return jsonify({"status": "error", "message": str(e)}), 500


@dashboard_bp.route("/history/<ticker>", methods=["GET"])
def get_history(ticker):
    try:
        days    = min(int(request.args.get("days", 30)), 365)
        df, err = _load_processed_df()

        if df is None:
            return jsonify({"status": "error", "message": err}), 404

        rows = _find_ticker_rows(df, ticker).tail(days)

        if len(rows) == 0:
            return jsonify({"status": "success", "ticker": ticker, "days": days,
                            "count": 0, "history": [],
                            "note": f"No history for {ticker}"}), 200

        history = [
            {"date":   r["Date"].strftime("%Y-%m-%d"),
             "open":   round(float(r["Open"]),  2),
             "high":   round(float(r["High"]),  2),
             "low":    round(float(r["Low"]),   2),
             "close":  round(float(r["Close"]), 2),
             "volume": int(r.get("ShareVolume", 0))}
            for _, r in rows.iterrows()
        ]

        return jsonify({
            "status": "success", "ticker": ticker,
            "days": days, "count": len(history), "history": history
        }), 200

    except Exception as e:
        logger.error(f"get_history {ticker}: {e}", exc_info=True)
        return jsonify({"status": "error", "message": str(e)}), 500


@dashboard_bp.route("/predict", methods=["GET"])
def predict():
    """
    GET /api/dashboard/predict?ticker=JKH.N0000&date=2026-03-26&price=142.50

    Automatically handles both:
    - Boosted models (9 engineered features)
    - Original models (32 base features)
    by reading feature_names from the saved .pkl and building the
    correct feature vector on-the-fly.
    """
    try:
        ticker    = request.args.get("ticker")
        pred_date = request.args.get(
            "date",
            (date.today() + timedelta(days=1)).strftime("%Y-%m-%d")
        )
        price_str = request.args.get("price")

        if not ticker:
            return jsonify({"status": "error", "message": "?ticker= required"}), 400

        # Get live price
        if price_str:
            live_price = float(price_str)
        else:
            fetcher = _get_fetcher()
            quote   = fetcher.get_stock_quote(ticker) if fetcher else None
            if quote and quote.get("last_price"):
                live_price = float(quote["last_price"])
            else:
                df, _ = _load_processed_df()
                if df is not None:
                    rows = _find_ticker_rows(df, ticker).tail(1)
                    live_price = float(rows.iloc[0]["Close"]) if len(rows) else 100.0
                else:
                    live_price = 100.0

        prediction = _run_prediction(ticker, live_price, pred_date)

        return jsonify({
            "status":     "success",
            "ticker":     ticker,
            "date":       pred_date,
            "live_price": round(live_price, 2),
            "prediction": prediction,
        }), 200

    except Exception as e:
        logger.error(f"predict: {e}", exc_info=True)
        return jsonify({"status": "error", "message": str(e)}), 500


@dashboard_bp.route("/regime", methods=["GET"])
def get_regime():
    try:
        from indicators.regime_classifier import RegimeClassifier
        result = RegimeClassifier(_cfg).get_current_regime()
        return jsonify({"status": "success", "regime": result}), 200
    except Exception as e:
        logger.error(f"get_regime: {e}", exc_info=True)
        return jsonify({"status": "error", "message": str(e)}), 500


@dashboard_bp.route("/market-condition", methods=["GET"])
def get_market_condition():
    try:
        from indicators.regime_classifier   import RegimeClassifier
        from indicators.market_condition    import MarketConditionIndicator
        import numpy as np

        regime_result    = RegimeClassifier(_cfg).get_current_regime()
        condition_result = {"condition": "UNKNOWN", "volatility_pct": None,
                            "description": "No data available"}

        df, _ = _load_processed_df()
        if df is not None:
            mc    = MarketConditionIndicator(_cfg)
            mc_df = mc.calculate_market_condition(df)
            agg   = mc.aggregate_market_condition(mc_df)
            condition_result = {
                "condition":     agg.get("overall_condition", "UNKNOWN"),
                "volatility_pct": round(agg.get("avg_volatility", 0) * 100, 4),
                "description":   f"{agg.get('overall_condition','UNKNOWN')} market conditions",
                "distribution":  agg.get("condition_distribution", {}),
            }

        return jsonify({
            "status":    "success",
            "condition": condition_result,
            "regime":    regime_result,
        }), 200

    except Exception as e:
        logger.error(f"get_market_condition: {e}", exc_info=True)
        return jsonify({"status": "error", "message": str(e)}), 500


@dashboard_bp.route("/debug/<ticker>", methods=["GET"])
def debug_ticker(ticker):
    """Debug endpoint — shows which model and feature set will be used."""
    try:
        df, df_err = _load_processed_df()
        model_obj, model_id, feature_names, model_err = _load_best_model()

        result = {
            "ticker_requested":     ticker,
            "processed_csv_exists": df is not None,
            "processed_csv_error":  df_err,
            "model_available":      model_obj is not None,
            "model_id":             model_id,
            "model_error":          model_err,
            "feature_count":        len(feature_names) if feature_names else 0,
            "feature_set_type":     "boosted" if _is_boosted_feature_set(feature_names) else "base",
            "first_5_features":     feature_names[:5] if feature_names else [],
        }

        if df is not None:
            ticker_rows = _find_ticker_rows(df, ticker)
            result.update({
                "total_rows_in_csv":     len(df),
                "unique_tickers_in_csv": df["Ticker"].nunique(),
                "rows_found_for_ticker": len(ticker_rows),
                "date_range": {
                    "min": str(ticker_rows["Date"].min()) if len(ticker_rows) else None,
                    "max": str(ticker_rows["Date"].max()) if len(ticker_rows) else None,
                },
            })

        return jsonify({"status": "success", "debug": result}), 200

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500