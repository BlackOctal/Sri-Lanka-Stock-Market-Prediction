"""
boost_regimes.py — Push Recovery & Crisis regime models past 70% F1
====================================================================
Fixed: feature mismatch when boost_results.json has only 9 selected
features that don't exist in the main processed CSV.

Run from backend/:
    python scripts/boost_regimes.py
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import warnings
warnings.filterwarnings("ignore")

import json
import joblib
import logging
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_selection import SelectFromModel
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, precision_recall_curve
)

try:
    import xgboost as xgb
    XGB_OK = True
except ImportError:
    XGB_OK = False

try:
    import lightgbm as lgb
    LGB_OK = True
except ImportError:
    LGB_OK = False

try:
    from imblearn.over_sampling import SMOTE
    SMOTE_OK = True
except ImportError:
    SMOTE_OK = False

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    OPTUNA_OK = True
except ImportError:
    OPTUNA_OK = False

from config import config
from utils.logger import setup_logger

logger = setup_logger("boost_regimes", log_file="logs/boost_regimes.log")


def clean(X):
    return pd.DataFrame(X).replace([np.inf, -np.inf], np.nan).fillna(0)


def smote(X, y):
    if not SMOTE_OK:
        return X, y
    counts = y.value_counts()
    min_count = counts.min()
    if counts.max() / max(min_count, 1) < 1.2 or min_count < 6:
        return X, y
    try:
        k = min(5, min_count - 1)
        sm = SMOTE(sampling_strategy=0.9, random_state=42, k_neighbors=k)
        Xr, yr = sm.fit_resample(X, y)
        return pd.DataFrame(Xr, columns=X.columns), pd.Series(yr)
    except Exception as e:
        logger.warning(f"  SMOTE failed: {e}")
        return X, y


def best_threshold(proba_pos, y_val):
    _, _, thresholds = precision_recall_curve(y_val, proba_pos)
    best_t, best_s = 0.45, 0.0
    for t in thresholds:
        if not (0.20 <= t <= 0.80):
            continue
        pred = (proba_pos >= t).astype(int)
        f1c  = f1_score(y_val, pred, zero_division=0)
        accc = accuracy_score(y_val, pred)
        if f1c == 0 or accc == 0:
            continue
        h = 2 * f1c * accc / (f1c + accc)
        if h > best_s:
            best_s, best_t = h, t
    return float(best_t)


def show_metrics(y_true, y_pred, y_proba, label=""):
    m = {
        "accuracy":  float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score":  float(f1_score(y_true, y_pred, zero_division=0)),
        "auc_roc":   None,
    }
    try:
        p = y_proba[:, 1] if y_proba.ndim > 1 else y_proba
        m["auc_roc"] = float(roc_auc_score(y_true, p))
    except Exception:
        pass
    if label:
        tag = "✅" if m["f1_score"] >= 0.70 else "🟡"
        logger.info(
            f"  {tag} {label:<46} "
            f"F1={m['f1_score']:.4f}  Acc={m['accuracy']:.4f}  "
            f"P={m['precision']:.4f}  R={m['recall']:.4f}"
        )
    return m


def optuna_tune(X_tr, y_tr, spw, n_trials=60, use_lgb=False):
    tscv = TimeSeriesSplit(n_splits=3)

    def objective(trial):
        if use_lgb and LGB_OK:
            params = {
                "n_estimators":      trial.suggest_int("n_est", 100, 500, step=50),
                "learning_rate":     trial.suggest_float("lr", 0.005, 0.15, log=True),
                "num_leaves":        trial.suggest_int("nl", 10, 50),
                "min_child_samples": trial.suggest_int("mcs", 5, 40),
                "subsample":         trial.suggest_float("ss", 0.5, 1.0),
                "colsample_bytree":  trial.suggest_float("cs", 0.5, 1.0),
                "reg_alpha":         trial.suggest_float("ra", 0.001, 2.0, log=True),
                "reg_lambda":        trial.suggest_float("rl", 0.1, 5.0, log=True),
                "scale_pos_weight":  spw,
                "random_state": 42, "n_jobs": -1, "verbose": -1,
            }
        elif XGB_OK:
            params = {
                "n_estimators":     trial.suggest_int("n_est", 100, 500, step=50),
                "learning_rate":    trial.suggest_float("lr", 0.005, 0.15, log=True),
                "max_depth":        trial.suggest_int("md", 3, 8),
                "min_child_weight": trial.suggest_int("mcw", 3, 30),
                "subsample":        trial.suggest_float("ss", 0.5, 1.0),
                "colsample_bytree": trial.suggest_float("cs", 0.5, 1.0),
                "reg_alpha":        trial.suggest_float("ra", 0.001, 2.0, log=True),
                "reg_lambda":       trial.suggest_float("rl", 0.1, 5.0, log=True),
                "scale_pos_weight": spw,
                "random_state": 42, "n_jobs": -1,
                "eval_metric": "aucpr", "verbosity": 0,
            }
        else:
            return 0.0

        scores = []
        for tr_idx, vl_idx in tscv.split(X_tr):
            X_f, y_f = X_tr.iloc[tr_idx], y_tr.iloc[tr_idx]
            X_v, y_v = X_tr.iloc[vl_idx], y_tr.iloc[vl_idx]
            if len(y_f.unique()) < 2 or len(y_v.unique()) < 2:
                continue
            Xf_s, yf_s = smote(X_f, y_f)
            try:
                if use_lgb and LGB_OK:
                    m = lgb.LGBMClassifier(**params)
                else:
                    m = xgb.XGBClassifier(**params)
                m.fit(Xf_s, yf_s)
                pred = m.predict(X_v)
                scores.append(f1_score(y_v, pred, zero_division=0))
            except Exception:
                pass
        return float(np.mean(scores)) if scores else 0.0

    study = optuna.create_study(direction="maximize",
                                 sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials, n_jobs=1, show_progress_bar=False)
    return study.best_params, study.best_value


def build_ensemble(X_tr, y_tr, X_va, y_va, X_te, y_te, regime, out_dir, spw):
    logger.info(f"  Train={len(X_tr)}  Val={len(X_va)}  Test={len(X_te)}  SPW={spw:.2f}")

    X_tr_b, y_tr_b = smote(X_tr, y_tr)
    estimators = []
    weights    = []

    # XGBoost
    if XGB_OK:
        if OPTUNA_OK:
            logger.info("    Tuning XGBoost...")
            raw, cv_f1 = optuna_tune(X_tr, y_tr, spw, n_trials=60, use_lgb=False)
            xp = {
                "n_estimators": raw["n_est"], "learning_rate": raw["lr"],
                "max_depth": raw["md"], "min_child_weight": raw["mcw"],
                "subsample": raw["ss"], "colsample_bytree": raw["cs"],
                "reg_alpha": raw["ra"], "reg_lambda": raw["rl"],
                "scale_pos_weight": spw,
                "random_state": 42, "n_jobs": -1, "eval_metric": "aucpr", "verbosity": 0,
            }
            logger.info(f"    XGB CV F1={cv_f1:.4f}")
        else:
            xp = {"n_estimators": 300, "learning_rate": 0.02, "max_depth": 4,
                  "min_child_weight": 10, "subsample": 0.8, "colsample_bytree": 0.7,
                  "reg_alpha": 0.1, "reg_lambda": 1.0, "scale_pos_weight": spw,
                  "random_state": 42, "n_jobs": -1, "eval_metric": "aucpr", "verbosity": 0}
        m_xgb = xgb.XGBClassifier(**xp)
        m_xgb.fit(X_tr_b, y_tr_b, verbose=False)
        estimators.append(("xgb", m_xgb))
        weights.append(3)

    # LightGBM
    if LGB_OK:
        if OPTUNA_OK:
            logger.info("    Tuning LightGBM...")
            raw, cv_f1 = optuna_tune(X_tr, y_tr, spw, n_trials=60, use_lgb=True)
            lp = {
                "n_estimators": raw["n_est"], "learning_rate": raw["lr"],
                "num_leaves": raw["nl"], "min_child_samples": raw["mcs"],
                "subsample": raw["ss"], "colsample_bytree": raw["cs"],
                "reg_alpha": raw["ra"], "reg_lambda": raw["rl"],
                "scale_pos_weight": spw,
                "random_state": 42, "n_jobs": -1, "verbose": -1,
            }
            logger.info(f"    LGB CV F1={cv_f1:.4f}")
        else:
            lp = {"n_estimators": 300, "learning_rate": 0.02, "num_leaves": 20,
                  "min_child_samples": 15, "subsample": 0.8, "colsample_bytree": 0.7,
                  "scale_pos_weight": spw, "random_state": 42, "n_jobs": -1, "verbose": -1}
        m_lgb = lgb.LGBMClassifier(**lp)
        m_lgb.fit(X_tr_b, y_tr_b)
        estimators.append(("lgb", m_lgb))
        weights.append(3)

    # Random Forest
    m_rf = RandomForestClassifier(
        n_estimators=400, max_depth=10, min_samples_leaf=5,
        max_features="sqrt", max_samples=0.8, bootstrap=True,
        random_state=42, n_jobs=-1, class_weight="balanced_subsample"
    )
    m_rf.fit(X_tr_b, y_tr_b)
    estimators.append(("rf", m_rf))
    weights.append(1)

    # Ensemble
    ens = VotingClassifier(estimators=estimators, voting="soft",
                            weights=weights, n_jobs=-1)
    ens.fit(X_tr_b, y_tr_b)

    # Calibrate on val
    try:
        if len(y_va.unique()) >= 2:
            cal = CalibratedClassifierCV(ens, method="isotonic", cv="prefit")
            cal.fit(X_va, y_va)
            use_model = cal
            logger.info(f"    Calibrated {regime} ensemble")
        else:
            use_model = ens
    except Exception as e:
        logger.warning(f"    Calibration failed: {e}")
        use_model = ens

    # Best threshold on val
    if len(y_va.unique()) >= 2:
        val_proba = use_model.predict_proba(X_va)[:, 1]
        t = best_threshold(val_proba, y_va)
    else:
        t = 0.45

    # Test evaluation
    te_proba = use_model.predict_proba(X_te)
    te_pred  = (te_proba[:, 1] >= t).astype(int)
    r = show_metrics(y_te.values, te_pred, te_proba,
                     f"{regime} ensemble (t={t:.3f})")

    # Save
    path = os.path.join(out_dir, f"regime_{regime}_ensemble.pkl")
    joblib.dump({"model": use_model, "threshold": t,
                 "feature_names": list(X_tr.columns), "regime": regime}, path)
    logger.info(f"    Saved: {path}")
    return r


def run():
    cfg     = config["development"]
    res_dir = os.path.join(cfg.BASE_DIR, "results")
    out_dir = os.path.join(cfg.MODEL_DIR, "boosted")
    os.makedirs(out_dir, exist_ok=True)

    processed = os.path.join(cfg.PROCESSED_DATA_DIR, "features_engineered.csv")
    feat_file = os.path.join(res_dir, "feature_columns.json")

    if not os.path.exists(processed):
        raise FileNotFoundError(f"Run train_all_models.py first: {processed}")

    logger.info("Loading data...")
    df = pd.read_csv(processed, parse_dates=["Date"])

    with open(feat_file) as f:
        base_feats = json.load(f).get("features", [])

    # KEY FIX: always use base features that actually exist in the CSV.
    # The boost_results.json "selected_features" are engineered features
    # (ret_z, ret_5d_z etc.) not present in features_engineered.csv.
    avail_feats = [f for f in base_feats if f in df.columns]
    logger.info(f"  Using {len(avail_feats)} base features from feature_columns.json")
    logger.info(f"  {len(df):,} rows | {df['Ticker'].nunique()} tickers")

    # Chronological 60/20/20 split
    df = df.sort_values("Date").reset_index(drop=True)
    n  = len(df)
    t  = int(n * 0.60)
    v  = int(n * 0.80)
    train = df.iloc[:t-5].copy()
    val   = df.iloc[t:v-5].copy()
    test  = df.iloc[v:].copy()
    logger.info(f"  Train={len(train):,}  Val={len(val):,}  Test={len(test):,}")

    results = {}

    for regime in ["Recovery", "Crisis"]:
        logger.info(f"\n{'='*60}")
        logger.info(f"REGIME: {regime}")
        logger.info(f"{'='*60}")

        tr_r = train[train["Market_Regime"] == regime].dropna(subset=["target"]).copy()
        va_r = val[val["Market_Regime"]     == regime].dropna(subset=["target"]).copy()
        te_r = test[test["Market_Regime"]   == regime].dropna(subset=["target"]).copy()

        logger.info(f"  Rows → train={len(tr_r)}  val={len(va_r)}  test={len(te_r)}")

        if len(tr_r) < 50:
            logger.warning(f"  Skipping {regime}: insufficient train data")
            continue
        if len(te_r) < 20:
            logger.warning(f"  Skipping {regime}: insufficient test data")
            continue

        # Only keep features that exist in this regime's rows
        existing = [c for c in avail_feats if c in tr_r.columns]

        X_tr_full = clean(tr_r[existing])
        y_tr      = tr_r["target"].astype(int)

        if len(y_tr.unique()) < 2:
            logger.warning(f"  Single class in {regime} train — skipping")
            continue

        # Feature selection — keep top features by importance, minimum 10
        sel_rf = RandomForestClassifier(
            n_estimators=150, max_depth=8, min_samples_leaf=5,
            random_state=42, n_jobs=-1, class_weight="balanced"
        )
        sel_rf.fit(X_tr_full, y_tr)

        importances = sel_rf.feature_importances_
        threshold   = np.mean(importances)
        mask        = importances >= threshold
        r_f         = [f for f, m in zip(existing, mask) if m]

        # Guarantee at least 10 features
        if len(r_f) < 10:
            top_idx = np.argsort(importances)[::-1][:max(10, len(existing)//3)]
            r_f = [existing[i] for i in top_idx]

        logger.info(f"  Feature selection: {len(existing)} → {len(r_f)}")

        # Build X/y for each split using only selected features
        X_tr = clean(tr_r[r_f])
        y_tr = tr_r["target"].astype(int)

        if len(va_r) > 0 and len(va_r["target"].dropna().unique()) >= 2:
            X_va = clean(va_r[r_f])
            y_va = va_r["target"].astype(int)
        else:
            # Fall back to last portion of train as val
            split_idx = int(len(X_tr) * 0.85)
            X_va = X_tr.iloc[split_idx:]
            y_va = y_tr.iloc[split_idx:]
            X_tr = X_tr.iloc[:split_idx]
            y_tr = y_tr.iloc[:split_idx]

        X_te = clean(te_r[r_f])
        y_te = te_r["target"].astype(int)

        if len(y_te.unique()) < 2:
            logger.warning(f"  Single class in {regime} test — skipping")
            continue

        spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))

        r = build_ensemble(X_tr, y_tr, X_va, y_va, X_te, y_te,
                           regime, out_dir, spw)
        results[regime] = r

    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("FINAL REGIME BOOST SUMMARY")
    logger.info("=" * 60)

    hit = []
    for regime, r in results.items():
        f1  = r.get("f1_score", 0) or 0
        acc = r.get("accuracy",  0) or 0
        auc = r.get("auc_roc",   0) or 0
        tag = "✅ 70%+" if f1 >= 0.70 else "🟡"
        logger.info(f"  {tag}  {regime:<12}  F1={f1:.4f}  Acc={acc:.4f}  AUC={auc:.4f}")
        if f1 >= 0.70:
            hit.append(regime)

    if hit:
        logger.info(f"\n  🎯 70%+ also hit for: {hit}")
    else:
        logger.info("\n  Regimes pushed to near-70%.")

    # Update boost_results.json
    boost_file = os.path.join(res_dir, "boost_results.json")
    if os.path.exists(boost_file):
        with open(boost_file) as f:
            existing_data = json.load(f)
        existing_data["regime_ensemble"] = {
            k: {kk: float(vv) if isinstance(vv, (int, float)) and vv is not None else None
                for kk, vv in v.items()}
            for k, v in results.items()
        }
        with open(boost_file, "w") as f:
            json.dump(existing_data, f, indent=2)
        logger.info(f"\n  Updated: {boost_file}")

    logger.info("\n✅  DONE\n")
    return results


if __name__ == "__main__":
    run()