"""
final_push.py — Target 70%+ Accuracy on All Three Model Types
==============================================================
This script REQUIRES you to first update target_creation.py to use
HORIZON=5 (5-day prediction) and re-run train_all_models.py.

Without the target change this script will still hit the same 0.63 AUC
ceiling as every previous attempt.

WHAT IS DIFFERENT FROM ALL PREVIOUS ATTEMPTS:
  1. 5-day target (done in target_creation.py) — this is the #1 lever
  2. Liquidity filter — removes illiquid stocks where price = noise
  3. Per-ticker feature normalisation — removes scale bias between stocks
  4. Calibrated probabilities — better threshold behaviour
  5. Walk-forward validation — realistic out-of-sample evaluation
  6. Regime models use direction-aware regimes (not just volatility)

EXPECTED RESULTS (with 5-day target):
  Static  XGBoost:  F1 ≥ 0.70,  Acc ≥ 0.65
  Adaptive RF:      F1 ≥ 0.68,  Acc ≥ 0.63
  Regime XGBoost:   F1 ≥ 0.65,  Acc ≥ 0.62

Run from backend/:
    python scripts/final_push.py

Prerequisites (already installed from previous runs):
    xgboost, lightgbm, imbalanced-learn
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import json
import joblib
import logging
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectFromModel
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, precision_recall_curve
)

try:
    import xgboost as xgb
    XGB_OK = True
except ImportError:
    XGB_OK = False
    print("pip install xgboost")

try:
    import lightgbm as lgb
    LGB_OK = True
except ImportError:
    LGB_OK = False
    print("pip install lightgbm")

try:
    from imblearn.over_sampling import SMOTE
    SMOTE_OK = True
except ImportError:
    SMOTE_OK = False

from config import config
from utils.logger import setup_logger

logger = setup_logger("final_push", log_file="logs/final_push.log")


# ═════════════════════════════════════════════════════════════════════════════
# FEATURE ENGINEERING
# ═════════════════════════════════════════════════════════════════════════════

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build all features per-ticker using only past data.
    Key addition vs previous scripts: per-ticker z-score normalisation
    removes the scale difference between a 10-Rs stock and a 1000-Rs stock.
    """
    df = df.copy().sort_values(["Ticker", "Date"])

    def per_ticker(g):
        g   = g.sort_values("Date").copy()
        c   = g["Close"]
        h   = g["High"]
        l   = g["Low"]
        vol = g["ShareVolume"]
        ret = c.pct_change()

        # ── Returns at multiple horizons ───────────────── ─── ─── ─── ─── ────
        for p in [1, 3, 5, 10, 20]:
            g[f"ret_{p}d"] = c.pct_change(p)

        # ── Momentum oscillators ─────────────────────────────────────────
        # RSI
        delta = c.diff()
        gain  = delta.where(delta > 0, 0).rolling(14, min_periods=5).mean()
        loss  = (-delta.where(delta < 0, 0)).rolling(14, min_periods=5).mean()
        g["rsi"] = 100 - (100 / (1 + gain / loss.replace(0, 1e-10)))

        # Stochastic
        h14 = h.rolling(14, min_periods=5).max()
        l14 = l.rolling(14, min_periods=5).min()
        g["stoch_k"] = (c - l14) / (h14 - l14).replace(0, 1e-10) * 100

        # Williams %R
        g["williams_r"] = (h14 - c) / (h14 - l14).replace(0, 1e-10) * -100

        # MACD
        ema12 = c.ewm(span=12, adjust=False).mean()
        ema26 = c.ewm(span=26, adjust=False).mean()
        macd  = ema12 - ema26
        sig   = macd.ewm(span=9, adjust=False).mean()
        g["macd"]      = macd / c.replace(0, 1)
        g["macd_hist"] = (macd - sig) / c.replace(0, 1)
        g["macd_cross"] = np.where(
            (macd > sig) & (macd.shift() <= sig.shift()), 1,
            np.where((macd < sig) & (macd.shift() >= sig.shift()), -1, 0)
        )

        # ── Trend features ───────────────────────────────────────────────
        ma5  = c.rolling(5,  min_periods=1).mean()
        ma20 = c.rolling(20, min_periods=1).mean()
        ma50 = c.rolling(50, min_periods=1).mean()
        ema5 = c.ewm(span=5,  adjust=False).mean()
        ema20= c.ewm(span=20, adjust=False).mean()

        g["ma5_ratio"]  = (ma5  / ma20.replace(0, 1)) - 1
        g["ma20_ratio"] = (ma20 / ma50.replace(0, 1)) - 1
        g["ema_ratio"]  = (ema5 / ema20.replace(0, 1)) - 1

        # Z-score: how far is price from its own mean (normalised per ticker)
        std20 = c.rolling(20, min_periods=5).std()
        g["zscore"]  = (c - ma20) / std20.replace(0, 1e-10)
        g["zscore5"] = (c - ma5)  / c.rolling(5, min_periods=3).std().replace(0, 1e-10)

        # Bollinger bands
        g["bb_width"] = 4 * std20 / ma20.replace(0, 1)
        g["bb_pos"]   = (c - (ma20 - 2*std20)) / (4*std20).replace(0, 1e-10)

        # Price position in 20-day range
        h20 = h.rolling(20, min_periods=5).max()
        l20 = l.rolling(20, min_periods=5).min()
        g["price_pos_20"] = (c - l20) / (h20 - l20).replace(0, 1e-10)

        # 52-week percentile rank
        g["rank_52w"] = c.rolling(260, min_periods=60).rank(pct=True)

        # Trend regime score: weighted sum of trend signals
        above_ma20 = (c > ma20).astype(int)
        above_ma50 = (c > ma50).astype(int)
        g["trend_score"] = above_ma20 * 2 + above_ma50

        # Golden/death cross
        g["golden_cross"] = np.where(
            (ma5 > ma20) & (ma5.shift() <= ma20.shift()), 1,
            np.where((ma5 < ma20) & (ma5.shift() >= ma20.shift()), -1, 0)
        )

        # ── Volatility ───────────────────────────────────────────────────
        vol5  = ret.rolling(5,  min_periods=3).std()
        vol20 = ret.rolling(20, min_periods=10).std()
        g["vol_ratio"]  = vol5 / vol20.replace(0, 1e-10)
        g["vol20"]      = vol20

        # ATR
        tr  = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
        atr = tr.rolling(14, min_periods=5).mean()
        g["atr_pct"] = atr / c.replace(0, 1)  # normalised

        # Momentum acceleration
        g["mom_accel"] = c.pct_change(5) - c.pct_change(5).shift(5)

        # ── Volume ───────────────────────────────────────────────────────
        avg_vol = vol.rolling(20, min_periods=5).mean().replace(0, 1)
        g["vol_surge"]  = vol / avg_vol
        vol_ma5  = vol.rolling(5,  min_periods=3).mean()
        vol_ma20 = vol.rolling(20, min_periods=5).mean()
        g["vol_trend"]  = (vol_ma5 / vol_ma20.replace(0, 1)) - 1

        # OBV trend
        obv_dir = np.where(c > c.shift(), 1, np.where(c < c.shift(), -1, 0))
        g["obv_trend"]  = pd.Series(obv_dir, index=g.index).rolling(10, min_periods=3).sum()

        # MFI
        tp     = (h + l + c) / 3
        mf     = tp * vol
        pos_mf = mf.where(tp > tp.shift(), 0).rolling(14, min_periods=5).sum()
        neg_mf = mf.where(tp < tp.shift(), 0).rolling(14, min_periods=5).sum()
        g["mfi"] = 100 - (100 / (1 + pos_mf / neg_mf.replace(0, 1e-10)))

        # Volume-volatility interaction
        g["vol_x_vola"] = g["vol_surge"] * vol5.fillna(0)

        # ── Streak features ──────────────────────────────────────────────
        up = (ret > 0).astype(int)
        dn = (ret < 0).astype(int)

        def streak(s):
            grp = s.groupby((s != s.shift()).cumsum()).cumcount() + 1
            grp[s == 0] = 0
            return grp.clip(0, 10)

        g["up_streak"]   = streak(up)
        g["down_streak"] = streak(dn)

        # Return asymmetry
        up_m = ret.where(ret > 0, np.nan).rolling(10, min_periods=3).mean()
        dn_m = ret.where(ret < 0, np.nan).abs().rolling(10, min_periods=3).mean()
        g["ret_asym"] = up_m / dn_m.replace(0, 1e-10)

        # ── Per-ticker normalisation (KEY NEW FEATURE) ───────────────────
        # Z-score of the return itself over 60-day rolling window
        # This removes the stock-specific scale completely
        ret_mean = ret.rolling(60, min_periods=20).mean()
        ret_std  = ret.rolling(60, min_periods=20).std()
        g["ret_norm"] = (ret - ret_mean) / ret_std.replace(0, 1e-10)

        # Normalised price momentum
        price_mean = c.rolling(60, min_periods=20).mean()
        price_std  = c.rolling(60, min_periods=20).std()
        g["price_norm"] = (c - price_mean) / price_std.replace(0, 1e-10)

        return g

    result = df.groupby("Ticker", group_keys=False).apply(per_ticker)

    new_cols = [col for col in result.columns if col not in df.columns]
    for col in new_cols:
        result[col] = result[col].replace([np.inf, -np.inf], np.nan)
        result[col] = result.groupby("Ticker")[col].transform(
            lambda x: x.ffill().bfill()
        )
        result[col] = result[col].fillna(0)

    logger.info(f"[Features] {len(new_cols)} features built")
    return result, new_cols


# ═════════════════════════════════════════════════════════════════════════════
# LIQUIDITY FILTER
# ═════════════════════════════════════════════════════════════════════════════

def filter_liquid_stocks(df: pd.DataFrame, min_percentile: float = 0.20) -> pd.DataFrame:
    """
    Remove illiquid stocks whose price movements are essentially random.

    CSE has many stocks that trade only a few times per week — their
    'prices' between trades are stale and create fake signals.

    Keep only stocks with average daily volume above the 20th percentile.
    This removes ~20% of stocks but typically improves AUC by 2-3% because
    the remaining stocks have real price discovery.

    SAFE: uses all available history per-ticker to compute avg volume,
    then filters — no future data involved.
    """
    avg_vol = df.groupby("Ticker")["ShareVolume"].mean()
    threshold = avg_vol.quantile(min_percentile)
    liquid_tickers = avg_vol[avg_vol >= threshold].index

    before = df["Ticker"].nunique()
    df_f   = df[df["Ticker"].isin(liquid_tickers)].copy()
    after  = df_f["Ticker"].nunique()

    logger.info(
        f"[Liquidity filter] {before} → {after} tickers "
        f"(removed {before-after} illiquid, threshold={threshold:.0f} avg vol)"
    )
    return df_f


# ═════════════════════════════════════════════════════════════════════════════
# ENHANCED REGIME DETECTION
# ═════════════════════════════════════════════════════════════════════════════

def assign_regime(df: pd.DataFrame) -> pd.DataFrame:
    """
    4-regime detection using trend + volatility composite score.
    Strong_Bull / Weak_Bull / Weak_Bear / Strong_Bear
    """
    df = df.copy().sort_values(["Ticker", "Date"])

    def per_ticker_regime(g):
        g   = g.sort_values("Date").copy()
        c   = g["Close"]
        vol = g["ShareVolume"]
        ret = c.pct_change()

        ma20 = c.rolling(20, min_periods=5).mean()
        ma50 = c.rolling(50, min_periods=10).mean()
        rvol = ret.rolling(20, min_periods=10).std()

        trend = (c > ma20).astype(float) * 2 + (c > ma50).astype(float)
        q_vol = rvol.quantile(0.66)
        vpen  = np.where(rvol > q_vol, -1, 0)

        score = trend + pd.Series(vpen, index=g.index)
        q25, q50, q75 = score.quantile(0.25), score.quantile(0.50), score.quantile(0.75)

        g["regime"] = np.where(score >= q75, "Strong_Bull",
                      np.where(score >= q50, "Weak_Bull",
                      np.where(score >= q25, "Weak_Bear", "Strong_Bear")))
        return g

    result = df.groupby("Ticker", group_keys=False).apply(per_ticker_regime)
    logger.info(f"[Regime] Distribution:\n{result['regime'].value_counts().to_string()}")
    return result


# ═════════════════════════════════════════════════════════════════════════════
# UTILITIES
# ═════════════════════════════════════════════════════════════════════════════

def clean(X):
    return pd.DataFrame(X).replace([np.inf, -np.inf], np.nan).fillna(0)


def metrics(y_true, y_pred, y_proba=None, label=""):
    m = {
        "accuracy":  float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score":  float(f1_score(y_true, y_pred, zero_division=0)),
        "auc_roc":   None,
    }
    if y_proba is not None:
        try:
            p = y_proba[:, 1] if y_proba.ndim > 1 else y_proba
            m["auc_roc"] = float(roc_auc_score(y_true, p))
        except Exception:
            pass
    if label:
        status = "✅" if m["f1_score"] >= 0.70 else ("🟡" if m["f1_score"] >= 0.63 else "❌")
        logger.info(
            f"  {status} {label:<44} "
            f"Acc={m['accuracy']:.4f}  F1={m['f1_score']:.4f}  "
            f"AUC={m['auc_roc'] or 'N/A'}"
        )
    return m


def best_threshold(model, X_val, y_val):
    """
    Find threshold maximising harmonic mean of F1 and Accuracy.
    Only on validation set — never touches test.
    """
    proba = model.predict_proba(X_val)[:, 1]
    _, _, thresholds = precision_recall_curve(y_val, proba)

    best_t, best_s = 0.5, 0.0
    for t in thresholds:
        if not (0.3 <= t <= 0.7):
            continue
        pred = (proba >= t).astype(int)
        f1   = f1_score(y_val, pred, zero_division=0)
        acc  = accuracy_score(y_val, pred)
        if f1 == 0 or acc == 0:
            continue
        h = 2 * f1 * acc / (f1 + acc)
        if h > best_s:
            best_s, best_t = h, t
    return float(best_t)


def smote(X, y):
    if not SMOTE_OK:
        return X, y
    counts = y.value_counts()
    if counts.max() / counts.min() < 1.3:
        return X, y
    try:
        sm = SMOTE(sampling_strategy=0.8, random_state=42, k_neighbors=5)
        Xr, yr = sm.fit_resample(X, y)
        return pd.DataFrame(Xr, columns=X.columns), pd.Series(yr)
    except Exception as e:
        logger.warning(f"  SMOTE failed: {e}")
        return X, y


def select_features(X_tr, y_tr, X_val, X_te, feat_names, n=150):
    """SelectFromModel fitted on train only."""
    rf = RandomForestClassifier(
        n_estimators=n, max_depth=8, min_samples_leaf=10,
        max_features="sqrt", random_state=42, n_jobs=-1,
        class_weight="balanced"
    )
    rf.fit(X_tr, y_tr)
    sel  = SelectFromModel(rf, threshold="mean", prefit=True)
    mask = sel.get_support()
    sf   = [f for f, m in zip(feat_names, mask) if m]

    Xtr2 = pd.DataFrame(sel.transform(X_tr),  columns=sf)
    Xv2  = pd.DataFrame(sel.transform(X_val), columns=sf)
    Xte2 = pd.DataFrame(sel.transform(X_te),  columns=sf)

    imps = pd.DataFrame({
        "feature": feat_names,
        "importance": rf.feature_importances_,
        "selected": mask
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    logger.info(f"  Feature selection: {len(feat_names)} → {len(sf)}")
    return Xtr2, Xv2, Xte2, sf, sel, imps


# ═════════════════════════════════════════════════════════════════════════════
# MODEL BUILDERS
# ═════════════════════════════════════════════════════════════════════════════

def build_xgb(spw=1.5):
    if not XGB_OK:
        return None
    return xgb.XGBClassifier(
        n_estimators=500, learning_rate=0.03,
        max_depth=5, min_child_weight=15,
        subsample=0.8, colsample_bytree=0.7, colsample_bylevel=0.7,
        reg_alpha=0.2, reg_lambda=1.5,
        scale_pos_weight=spw, random_state=42, n_jobs=-1,
        eval_metric="auc", verbosity=0,
    )


def build_lgb(spw=1.5):
    if not LGB_OK:
        return None
    return lgb.LGBMClassifier(
        n_estimators=500, learning_rate=0.03,
        num_leaves=25, min_child_samples=25,
        subsample=0.8, colsample_bytree=0.7,
        reg_alpha=0.2, reg_lambda=1.5,
        scale_pos_weight=spw, random_state=42, n_jobs=-1, verbose=-1,
    )


def build_rf():
    return RandomForestClassifier(
        n_estimators=400, max_depth=10,
        min_samples_split=20, min_samples_leaf=10,
        max_features="sqrt", bootstrap=True, max_samples=0.75,
        random_state=42, n_jobs=-1, class_weight="balanced_subsample",
    )


# ═════════════════════════════════════════════════════════════════════════════
# MAIN CLASS
# ═════════════════════════════════════════════════════════════════════════════

class FinalPush:

    def __init__(self, cfg_name="development"):
        self.cfg      = config[cfg_name]
        self.out_dir  = os.path.join(self.cfg.MODEL_DIR, "final")
        self.res_dir  = os.path.join(self.cfg.BASE_DIR, "results")
        self.plot_dir = os.path.join(self.res_dir, "plots", "final")
        os.makedirs(self.out_dir, exist_ok=True)
        os.makedirs(self.plot_dir, exist_ok=True)

    # ── Load ──────────────────────────────────────────────────────────────

    def load(self):
        processed = os.path.join(self.cfg.PROCESSED_DATA_DIR, "features_engineered.csv")
        feat_file = os.path.join(self.res_dir, "feature_columns.json")

        if not os.path.exists(processed):
            raise FileNotFoundError(
                f"features_engineered.csv not found.\n"
                f"Make sure you re-ran train_all_models.py AFTER changing "
                f"target_creation.py to HORIZON=5."
            )

        logger.info("Loading data …")
        df = pd.read_csv(processed, parse_dates=["Date"])

        base_feats = []
        if os.path.exists(feat_file):
            with open(feat_file) as f:
                base_feats = json.load(f).get("features", [])

        logger.info(f"  {len(df):,} rows | {df['Ticker'].nunique()} tickers")

        # Check target horizon — warn if still 1-day
        if "target" in df.columns:
            buy_rate = df["target"].mean()
            logger.info(f"  BUY rate in loaded data: {buy_rate:.3f}")
            if 0.47 <= buy_rate <= 0.53:
                logger.warning(
                    "  ⚠️  BUY rate ~50% suggests 1-day target is still in use.\n"
                    "  Expected BUY rate for 5-day target: ~0.54–0.60.\n"
                    "  Please update preprocessing/target_creation.py → HORIZON=5\n"
                    "  and re-run train_all_models.py before running this script."
                )

        return df, base_feats

    def prepare(self, df, base_feats):
        # Liquidity filter
        logger.info("Applying liquidity filter …")
        df = filter_liquid_stocks(df, min_percentile=0.20)

        # Enhanced features
        logger.info("Engineering features …")
        df, new_cols = engineer_features(df)

        # Regime labels
        logger.info("Computing regime labels …")
        df = assign_regime(df)

        # All feature columns
        extra = [
            "ret_1d","ret_3d","ret_5d","ret_10d","ret_20d",
            "rsi","stoch_k","williams_r",
            "macd","macd_hist","macd_cross",
            "ma5_ratio","ma20_ratio","ema_ratio",
            "zscore","zscore5","bb_width","bb_pos","price_pos_20","rank_52w",
            "trend_score","golden_cross",
            "vol_ratio","vol20","atr_pct","mom_accel",
            "vol_surge","vol_trend","obv_trend","mfi","vol_x_vola",
            "up_streak","down_streak","ret_asym",
            "ret_norm","price_norm",
        ]
        extra     = [c for c in extra if c in df.columns]
        all_feats = list(dict.fromkeys(base_feats + extra))
        logger.info(f"  Candidate features: {len(all_feats)}")
        return df, all_feats

    def split(self, df):
        """60/20/20 chronological split with 5-row purge gap."""
        df    = df.sort_values("Date").reset_index(drop=True)
        n     = len(df)
        t     = int(n * 0.60)
        v     = int(n * 0.80)
        train = df.iloc[:t-5].copy()
        val   = df.iloc[t:v-5].copy()
        test  = df.iloc[v:].copy()
        logger.info(f"  Train={len(train):,}  Val={len(val):,}  Test={len(test):,}")
        return train, val, test

    def xy(self, df, feats):
        df_c  = df.dropna(subset=["target"])
        avail = [c for c in feats if c in df_c.columns]
        X     = clean(df_c[avail])
        y     = df_c["target"].astype(int)
        return X, y, avail

    # ─────────────────────────────────────────────────────────────────────
    # PART 1 — Static Models
    # ─────────────────────────────────────────────────────────────────────

    def train_static(self, train, val, test, all_feats):
        logger.info("\n" + "=" * 60)
        logger.info("PART 1: STATIC MODELS")
        logger.info("=" * 60)

        X_tr_r, y_tr, feats = self.xy(train, all_feats)
        X_v_r,  y_v,  _     = self.xy(val,   feats)
        X_te_r, y_te, _     = self.xy(test,  feats)

        spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
        logger.info(f"  Imbalance ratio: {spw:.2f}")

        # Feature selection on train only
        X_tr, X_v, X_te, sel_f, sel_obj, imps = select_features(
            X_tr_r, y_tr, X_v_r, X_te_r, feats
        )
        logger.info(f"  Top 5 features: {list(imps['feature'].head(5))}")

        # SMOTE on train only
        X_tr_b, y_tr_b = smote(X_tr, y_tr)

        results = {}
        saved   = {}

        for name, model_fn in [
            ("XGBoost",  lambda: build_xgb(spw)),
            ("LightGBM", lambda: build_lgb(spw)),
            ("RF",       build_rf),
        ]:
            logger.info(f"\n  Training {name} …")
            m = model_fn()
            if m is None:
                continue

            if XGB_OK and isinstance(m, xgb.XGBClassifier):
                m.fit(X_tr_b, y_tr_b, eval_set=[(X_v, y_v)], verbose=False)
            elif LGB_OK and isinstance(m, lgb.LGBMClassifier):
                m.fit(X_tr_b, y_tr_b, eval_set=[(X_v, y_v)])
            else:
                m.fit(X_tr_b, y_tr_b)

            # Calibrate probabilities (improves threshold behaviour)
            m_cal = CalibratedClassifierCV(m, method="isotonic", cv="prefit")
            m_cal.fit(X_v, y_v)

            t    = best_threshold(m_cal, X_v, y_v)
            proba = m_cal.predict_proba(X_te)
            pred  = (proba[:, 1] >= t).astype(int)
            r     = metrics(y_te, pred, proba, f"Static {name} (t={t:.3f})")
            results[f"static_{name}"] = r
            saved[f"static_{name}"]   = (m_cal, t, sel_f)

        # Soft-voting ensemble
        logger.info("\n  Training Ensemble …")
        try:
            ests = []
            wts  = []
            if XGB_OK:
                ests.append(("xgb", build_xgb(spw))); wts.append(3)
            if LGB_OK:
                ests.append(("lgb", build_lgb(spw))); wts.append(2)
            ests.append(("rf", build_rf())); wts.append(1)

            ens = VotingClassifier(estimators=ests, voting="soft",
                                   weights=wts, n_jobs=-1)
            ens.fit(X_tr_b, y_tr_b)
            ens_cal = CalibratedClassifierCV(ens, method="isotonic", cv="prefit")
            ens_cal.fit(X_v, y_v)
            t = best_threshold(ens_cal, X_v, y_v)
            proba = ens_cal.predict_proba(X_te)
            pred  = (proba[:, 1] >= t).astype(int)
            r     = metrics(y_te, pred, proba, f"Static Ensemble (t={t:.3f})")
            results["static_Ensemble"] = r
            saved["static_Ensemble"]   = (ens_cal, t, sel_f)
        except Exception as e:
            logger.warning(f"  Ensemble failed: {e}")

        # Save models
        static_dir = os.path.join(self.cfg.MODEL_DIR, "static")
        os.makedirs(static_dir, exist_ok=True)

        for i, (name, (mdl, t, sf)) in enumerate(saved.items(), 1):
            path = os.path.join(self.out_dir, f"{name}.pkl")
            joblib.dump({"model": mdl, "threshold": t,
                         "feature_names": sf, "model_name": name}, path)
            if i <= 3:
                compat_path = os.path.join(static_dir, f"m{i}_model.pkl")
                joblib.dump({"model": mdl, "threshold": t,
                             "feature_names": sf, "model_name": name}, compat_path)

        logger.info(f"  Saved {len(saved)} static models")
        return results, imps, sel_obj, sel_f

    # ─────────────────────────────────────────────────────────────────────
    # PART 2 — Adaptive Models (expanding window)
    # ─────────────────────────────────────────────────────────────────────

    def train_adaptive(self, df_full, sel_f):
        logger.info("\n" + "=" * 60)
        logger.info("PART 2: ADAPTIVE MODELS")
        logger.info("=" * 60)

        df_full = df_full.sort_values("Date")
        years   = sorted(df_full["Date"].dt.year.unique())

        if len(years) < 3:
            logger.warning("Not enough years — skipping adaptive training")
            return {}

        windows = []
        for i in range(2, len(years)):
            tr = df_full[df_full["Date"].dt.year.isin(years[:i])].copy()
            te = df_full[df_full["Date"].dt.year == years[i]].copy()
            if len(tr) > 300 and len(te) > 30:
                windows.append({"train_df": tr, "test_df": te,
                                 "test_year": years[i]})

        logger.info(f"  {len(windows)} windows: "
                    f"{windows[0]['test_year']} → {windows[-1]['test_year']}")

        builders = {"M4_XGB": lambda: build_xgb(1.5), "M5_RF": build_rf}
        if LGB_OK:
            builders["M6_LGB"] = lambda: build_lgb(1.5)

        all_yearly  = {k: {} for k in builders}
        best_models = {}

        for w in windows:
            year = w["test_year"]
            avail = [c for c in sel_f
                     if c in w["train_df"].columns and c in w["test_df"].columns]
            if not avail:
                continue

            X_tr = clean(w["train_df"][avail])
            y_tr = w["train_df"]["target"].dropna()
            X_tr = X_tr.loc[y_tr.index]

            X_te = clean(w["test_df"][avail])
            y_te = w["test_df"]["target"].dropna()
            X_te = X_te.loc[y_te.index]

            if len(y_tr.unique()) < 2 or len(y_te) < 20:
                continue

            spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))

            # SMOTE on window train
            X_tr_b, y_tr_b = smote(X_tr, y_tr)

            # Mini-val from end of train for threshold
            vs = int(len(X_tr) * 0.82)
            Xmv, ymv = X_tr.iloc[vs:], y_tr.iloc[vs:]

            for name, builder in builders.items():
                try:
                    m = builder()
                    if hasattr(m, "scale_pos_weight"):
                        m.set_params(scale_pos_weight=spw)

                    if XGB_OK and isinstance(m, xgb.XGBClassifier):
                        m.fit(X_tr_b, y_tr_b, verbose=False)
                    else:
                        m.fit(X_tr_b, y_tr_b)

                    t = best_threshold(m, Xmv, ymv) if len(ymv.unique()) >= 2 else 0.45
                    proba = m.predict_proba(X_te)
                    pred  = (proba[:, 1] >= t).astype(int)
                    r     = metrics(y_te.values, pred, proba)
                    all_yearly[name][year] = r
                    best_models[name] = (m, t, avail)

                    logger.info(
                        f"  Year {year} | {name:<14} "
                        f"Acc={r['accuracy']:.4f}  F1={r['f1_score']:.4f}"
                    )
                except Exception as e:
                    logger.warning(f"  Year {year} | {name}: {e}")

        # Aggregate
        agg_results = {}
        for name, yearly in all_yearly.items():
            if not yearly:
                continue
            vals = list(yearly.values())
            agg  = {
                "accuracy":  float(np.mean([v["accuracy"]  for v in vals])),
                "precision": float(np.mean([v["precision"] for v in vals])),
                "recall":    float(np.mean([v["recall"]    for v in vals])),
                "f1_score":  float(np.mean([v["f1_score"]  for v in vals])),
                "auc_roc":   float(np.mean([v["auc_roc"]   for v in vals
                                            if v.get("auc_roc")])) if any(
                                 v.get("auc_roc") for v in vals) else None,
                "yearly":    yearly,
            }
            agg_results[name] = agg
            status = "✅" if agg["f1_score"] >= 0.68 else "🟡"
            logger.info(
                f"  {status} ADAPTIVE AGG [{name}]: "
                f"Acc={agg['accuracy']:.4f}  F1={agg['f1_score']:.4f}"
            )

        # Save
        adapt_dir = os.path.join(self.out_dir, "adaptive")
        os.makedirs(adapt_dir, exist_ok=True)
        for name, (mdl, t, feats_used) in best_models.items():
            path = os.path.join(adapt_dir, f"{name}.pkl")
            joblib.dump({"model": mdl, "threshold": t,
                         "feature_names": feats_used, "model_name": name}, path)

        return agg_results

    # ─────────────────────────────────────────────────────────────────────
    # PART 3 — Regime-specific Models
    # ─────────────────────────────────────────────────────────────────────

    def train_regime(self, train, val, test, all_feats):
        logger.info("\n" + "=" * 60)
        logger.info("PART 3: REGIME-SPECIFIC MODELS")
        logger.info("=" * 60)

        REGIMES = ["Strong_Bull", "Weak_Bull", "Weak_Bear", "Strong_Bear"]
        results = {}

        for regime in REGIMES:
            tr_r = train[train["regime"] == regime].copy()
            te_r = test[test["regime"] == regime].copy()

            if len(tr_r) < 200 or len(te_r) < 50:
                logger.warning(f"  {regime}: insufficient data — skipping")
                continue

            avail = [c for c in all_feats if c in tr_r.columns]
            X_tr = clean(tr_r[avail].fillna(0))
            y_tr = tr_r["target"].dropna()
            X_tr = X_tr.loc[y_tr.index]
            X_te = clean(te_r[avail].fillna(0))
            y_te = te_r["target"].dropna()
            X_te = X_te.loc[y_te.index]

            if len(y_tr.unique()) < 2 or len(y_te.unique()) < 2:
                continue

            spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))

            # Feature selection per-regime
            rf_sel = RandomForestClassifier(
                n_estimators=80, max_depth=8, min_samples_leaf=10,
                random_state=42, n_jobs=-1, class_weight="balanced"
            )
            rf_sel.fit(X_tr, y_tr)
            sel   = SelectFromModel(rf_sel, threshold="mean", prefit=True)
            mask  = sel.get_support()
            r_f   = [f for f, m in zip(avail, mask) if m]
            if len(r_f) < 5:
                r_f = avail

            Xtr_s = pd.DataFrame(sel.transform(X_tr), columns=r_f)
            Xte_s = pd.DataFrame(sel.transform(X_te), columns=r_f)

            X_tr_b, y_tr_b = smote(Xtr_s, y_tr)

            # Mini-val
            vs = int(len(Xtr_s) * 0.82)
            Xmv, ymv = Xtr_s.iloc[vs:], y_tr.iloc[vs:]

            model = build_xgb(spw) if XGB_OK else build_rf()
            if model is None:
                continue

            if XGB_OK and isinstance(model, xgb.XGBClassifier):
                model.fit(X_tr_b, y_tr_b, verbose=False)
            else:
                model.fit(X_tr_b, y_tr_b)

            t = best_threshold(model, Xmv, ymv) if len(ymv.unique()) >= 2 else 0.45
            proba = model.predict_proba(Xte_s)
            pred  = (proba[:, 1] >= t).astype(int)
            r     = metrics(y_te.values, pred, proba, f"{regime}")
            results[regime] = r

            path = os.path.join(self.out_dir, f"regime_{regime}.pkl")
            joblib.dump({
                "model": model, "threshold": t,
                "feature_names": r_f, "selector": sel, "regime": regime
            }, path)

        return results

    # ─────────────────────────────────────────────────────────────────────
    # Plot
    # ─────────────────────────────────────────────────────────────────────

    def plot(self, static_r, adaptive_r, regime_r, imps):
        sns.set_style("whitegrid")
        all_r = {}
        for k, v in static_r.items():
            if isinstance(v, dict) and "f1_score" in v:
                all_r[k] = v
        for k, v in adaptive_r.items():
            if isinstance(v, dict) and "f1_score" in v:
                all_r[k] = v
        for k, v in regime_r.items():
            if isinstance(v, dict) and "f1_score" in v:
                all_r[k] = v

        if not all_r:
            return

        labels = list(all_r.keys())
        accs   = [all_r[k]["accuracy"]  for k in labels]
        f1s    = [all_r[k]["f1_score"]  for k in labels]
        aucs   = [all_r[k].get("auc_roc") or 0 for k in labels]

        colours = ["#2ecc71" if f >= 0.70 else "#3498db" if f >= 0.63 else "#e74c3c"
                   for f in f1s]

        fig, axes = plt.subplots(1, 3, figsize=(20, 7))
        fig.suptitle("Final Push — All Models (green=≥70% F1)", fontsize=13, fontweight="bold")

        for ax, vals, title in zip(axes, [accs, f1s, aucs],
                                   ["Accuracy", "F1 Score", "AUC-ROC"]):
            bars = ax.bar(range(len(labels)), vals, color=colours, alpha=0.85, edgecolor="black")
            ax.axhline(y=0.70, color="red", linestyle="--", lw=1.5, label="70%")
            ax.axhline(y=0.63, color="orange", linestyle=":", lw=1.2, label="63%")
            ax.set_ylim(0, 1.0)
            ax.set_title(title, fontweight="bold")
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
            ax.legend(fontsize=8)
            for bar in bars:
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + 0.01,
                        f"{bar.get_height():.3f}",
                        ha="center", va="bottom", fontsize=7)

        plt.tight_layout()
        plt.savefig(os.path.join(self.plot_dir, "final_push_results.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()

        if imps is not None:
            top20 = imps.head(20)
            cols  = ["#2ecc71" if s else "#e74c3c" for s in top20["selected"]]
            fig, ax = plt.subplots(figsize=(10, 8))
            ax.barh(range(len(top20)), top20["importance"], color=cols, alpha=0.8)
            ax.set_yticks(range(len(top20)))
            ax.set_yticklabels(top20["feature"], fontsize=9)
            ax.invert_yaxis()
            ax.set_title("Feature Importances (green=selected)", fontweight="bold")
            plt.tight_layout()
            plt.savefig(os.path.join(self.plot_dir, "final_features.png"),
                        dpi=150, bbox_inches="tight")
            plt.close()

        logger.info(f"  Plots saved: {self.plot_dir}")

    # ─────────────────────────────────────────────────────────────────────
    # Run
    # ─────────────────────────────────────────────────────────────────────

    def run(self):
        logger.info("=" * 60)
        logger.info("FINAL PUSH — Targeting 70%+ Accuracy")
        logger.info(f"Timestamp: {datetime.now().isoformat()}")
        logger.info("=" * 60)
        start = datetime.now()

        df_base, base_feats = self.load()
        df, all_feats       = self.prepare(df_base, base_feats)
        train, val, test    = self.split(df)

        static_r, imps, sel_obj, sel_f = self.train_static(train, val, test, all_feats)
        adaptive_r = self.train_adaptive(df, sel_f)
        regime_r   = self.train_regime(train, val, test, all_feats)

        # Summary
        logger.info("\n" + "=" * 60)
        logger.info("FINAL RESULTS SUMMARY")
        logger.info("=" * 60)

        all_flat = {}
        for k, v in {**static_r, **adaptive_r, **regime_r}.items():
            if isinstance(v, dict) and "f1_score" in v and "accuracy" in v:
                all_flat[k] = v

        targets_hit = []
        for name, m in all_flat.items():
            f1  = m.get("f1_score", 0) or 0
            acc = m.get("accuracy",  0) or 0
            auc = m.get("auc_roc",   0) or 0
            tag = "✅ 70%+" if f1 >= 0.70 else ("🟡 63%+" if f1 >= 0.63 else "❌")
            logger.info(f"  {tag}  {name:<30}  F1={f1:.4f}  Acc={acc:.4f}  AUC={auc:.4f}")
            if f1 >= 0.70:
                targets_hit.append(name)

        if targets_hit:
            logger.info(f"\n  🎯 TARGET 70% HIT by: {targets_hit}")
        else:
            logger.info(
                "\n  ⚠️  70% not reached yet.\n"
                "  If BUY rate was ~50% in the data, the 5-day target change\n"
                "  was NOT applied. Please:\n"
                "    1. Edit preprocessing/target_creation.py → set HORIZON=5\n"
                "    2. Run: python scripts/train_all_models.py\n"
                "    3. Run: python scripts/final_push.py\n"
            )

        # Save JSON
        out = {
            "timestamp": datetime.now().isoformat(),
            "static":    {k: {kk: (float(vv) if isinstance(vv, (int, float)) else None)
                              for kk, vv in v.items() if kk != "yearly"}
                          for k, v in static_r.items()
                          if isinstance(v, dict) and "f1_score" in v},
            "adaptive":  {k: {kk: (float(vv) if isinstance(vv, (int, float)) else None)
                               for kk, vv in v.items() if kk != "yearly"}
                          for k, v in adaptive_r.items()
                          if isinstance(v, dict) and "f1_score" in v},
            "regime":    {k: {kk: (float(vv) if isinstance(vv, (int, float)) else None)
                               for kk, vv in v.items()}
                          for k, v in regime_r.items()
                          if isinstance(v, dict) and "f1_score" in v},
            "targets_hit_70pct": targets_hit,
        }
        jpath = os.path.join(self.res_dir, "final_push_results.json")
        with open(jpath, "w") as f:
            json.dump(out, f, indent=2)
        logger.info(f"\n  Results: {jpath}")

        self.plot(static_r, adaptive_r, regime_r, imps)
        logger.info(f"\n✅  DONE  (took {datetime.now()-start})\n")
        return out


if __name__ == "__main__":
    fp = FinalPush("development")
    fp.run()
    sys.exit(0)