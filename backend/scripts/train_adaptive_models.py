"""
Adaptive Model Training Script (M4, M5, M6) — WITH FULL CHARTS
================================================================
Trains each model year-by-year using an expanding window approach
AND generates the same charts as static training:

  Per-model charts (saved to results/plots/adaptive/<model_id>/):
    - confusion_matrix.png
    - roc_curve.png
    - prediction_distribution.png
    - actual_vs_predicted.png
    - accuracy_per_year.png      ← year-by-year accuracy bar chart
    - f1_trend.png               ← F1/Precision/Recall/AUC trend line
    - loss_curve.png             ← classification error over time

  Combined charts (saved to results/plots/):
    - adaptive_comparison.png    (all 3 adaptive models side by side)
    - static_vs_adaptive.png     (M1-M3 vs M4-M6 comparison)

Run this AFTER train_all_models.py has already run.

Usage:
  cd backend
  python scripts/train_adaptive_models.py
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import json
import joblib
from datetime import datetime
import logging

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, auc
)

from config import config
from utils.logger import setup_logger

logger = setup_logger('adaptive_training', log_file='logs/adaptive_training.log')
sns.set_style('whitegrid')
plt.rcParams['figure.dpi'] = 150


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def clean_features(X):
    return X.replace([np.inf, -np.inf], np.nan).fillna(0)


def compute_metrics(y_true, y_pred, y_proba=None):
    metrics = {
        "accuracy":  float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score":  float(f1_score(y_true, y_pred, zero_division=0)),
        "auc_roc":   None,
        "y_pred":    y_pred,
        "y_true":    y_true,
        "y_proba":   y_proba,
    }
    if y_proba is not None:
        try:
            prob_pos = y_proba[:, 1] if y_proba.ndim > 1 else y_proba
            metrics["auc_roc"] = float(roc_auc_score(y_true, prob_pos))
        except Exception:
            pass
    return metrics


def build_lr():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=1000, random_state=42, n_jobs=-1, class_weight="balanced"
        ))
    ])

def build_rf():
    return RandomForestClassifier(
        n_estimators=100, max_depth=10,
        min_samples_split=20, min_samples_leaf=10,
        random_state=42, n_jobs=-1, class_weight="balanced"
    )

def build_gb():
    return GradientBoostingClassifier(
        n_estimators=100, learning_rate=0.1, max_depth=5,
        min_samples_split=20, min_samples_leaf=10,
        random_state=42
    )


MODEL_BUILDERS = {
    "M4": ("Logistic Regression (Adaptive)", build_lr),
    "M5": ("Random Forest (Adaptive)",       build_rf),
    "M6": ("Gradient Boosting (Adaptive)",   build_gb),
}


# ─────────────────────────────────────────────────────────────────────────────
# Chart generators
# ─────────────────────────────────────────────────────────────────────────────

class ChartMaker:

    @staticmethod
    def confusion_matrix_chart(y_true, y_pred, model_name, save_path):
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(7, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['SELL', 'BUY'],
                    yticklabels=['SELL', 'BUY'], ax=ax)
        ax.set_title(f'Confusion Matrix\n{model_name}', fontweight='bold', fontsize=13)
        ax.set_ylabel('Actual')
        ax.set_xlabel('Predicted')
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"    Saved confusion_matrix → {save_path}")

    @staticmethod
    def roc_curve_chart(y_true, y_proba, model_name, save_path):
        prob_pos = y_proba[:, 1] if y_proba.ndim > 1 else y_proba
        fpr, tpr, _ = roc_curve(y_true, prob_pos)
        roc_auc_val = auc(fpr, tpr)
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.plot(fpr, tpr, color='darkorange', lw=2,
                label=f'ROC (AUC = {roc_auc_val:.4f})')
        ax.plot([0, 1], [0, 1], color='navy', lw=1.5, linestyle='--', label='Random')
        ax.set_xlim([0, 1]); ax.set_ylim([0, 1.05])
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(f'ROC Curve\n{model_name}', fontweight='bold', fontsize=13)
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"    Saved roc_curve → {save_path}")

    @staticmethod
    def prediction_distribution_chart(y_true, y_pred, y_proba, model_name, save_path):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        pred_counts = pd.Series(y_pred).value_counts().sort_index()
        axes[0].bar(['SELL (0)', 'BUY (1)'],
                    [pred_counts.get(0, 0), pred_counts.get(1, 0)],
                    color=['#e74c3c', '#2ecc71'], edgecolor='black', alpha=0.85)
        axes[0].set_title('Prediction Distribution', fontweight='bold')
        axes[0].set_ylabel('Count')
        for bar in axes[0].patches:
            axes[0].text(bar.get_x() + bar.get_width()/2,
                         bar.get_height() + 50,
                         f'{int(bar.get_height()):,}',
                         ha='center', va='bottom', fontsize=11)
        prob_pos = y_proba[:, 1] if y_proba.ndim > 1 else y_proba
        axes[1].hist(prob_pos, bins=40, alpha=0.75, color='steelblue', edgecolor='black')
        axes[1].axvline(x=0.5, color='red', linestyle='--', lw=2, label='Threshold 0.5')
        axes[1].set_title('BUY Probability Distribution', fontweight='bold')
        axes[1].set_xlabel('Predicted Probability')
        axes[1].set_ylabel('Frequency')
        axes[1].legend()
        fig.suptitle(f'{model_name} — Prediction Analysis', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"    Saved prediction_distribution → {save_path}")

    @staticmethod
    def actual_vs_predicted_chart(y_true, y_pred, model_name, save_path):
        sample_size = min(500, len(y_true))
        idx = np.sort(np.random.choice(len(y_true), sample_size, replace=False))
        fig, ax = plt.subplots(figsize=(14, 5))
        ax.plot(idx, y_true[idx], 'o-', label='Actual',    alpha=0.55, markersize=3)
        ax.plot(idx, y_pred[idx], 's-', label='Predicted', alpha=0.55, markersize=3)
        ax.set_title(f'Actual vs Predicted (sample {sample_size})\n{model_name}',
                     fontweight='bold', fontsize=13)
        ax.set_xlabel('Sample Index')
        ax.set_ylabel('Class  (0=SELL, 1=BUY)')
        ax.set_yticks([0, 1]); ax.set_yticklabels(['SELL', 'BUY'])
        ax.legend(); ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"    Saved actual_vs_predicted → {save_path}")

    @staticmethod
    def accuracy_per_year_chart(yearly_metrics, model_name, save_path):
        years  = sorted(yearly_metrics.keys())
        accs   = [yearly_metrics[y]['accuracy'] for y in years]
        f1s    = [yearly_metrics[y]['f1_score']  for y in years]
        x      = np.arange(len(years))
        width  = 0.38
        fig, ax = plt.subplots(figsize=(max(10, len(years)*1.2), 6))
        bars1 = ax.bar(x - width/2, accs, width, label='Accuracy',
                       color='#3498db', alpha=0.85, edgecolor='black')
        bars2 = ax.bar(x + width/2, f1s,  width, label='F1-Score',
                       color='#e67e22', alpha=0.85, edgecolor='black')
        ax.set_xticks(x)
        ax.set_xticklabels([str(y) for y in years], fontsize=11)
        ax.set_ylim(0, 1.1)
        ax.set_xlabel('Test Year', fontsize=12)
        ax.set_ylabel('Score',     fontsize=12)
        ax.set_title(f'Year-by-Year Accuracy & F1\n{model_name}',
                     fontweight='bold', fontsize=13)
        ax.legend(fontsize=11)
        ax.axhline(y=0.5, color='red', linestyle='--', lw=1.2, alpha=0.7)
        ax.grid(True, axis='y', alpha=0.3)
        for bar in bars1:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9)
        for bar in bars2:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"    Saved accuracy_per_year → {save_path}")

    @staticmethod
    def f1_trend_chart(yearly_metrics, model_name, save_path):
        years = sorted(yearly_metrics.keys())
        f1s   = [yearly_metrics[y]['f1_score']            for y in years]
        precs = [yearly_metrics[y]['precision']           for y in years]
        recs  = [yearly_metrics[y]['recall']              for y in years]
        aucs  = [yearly_metrics[y]['auc_roc'] or 0        for y in years]
        fig, ax = plt.subplots(figsize=(max(10, len(years)*1.2), 6))
        ax.plot(years, f1s,   'o-', lw=2.5, color='#e67e22', label='F1-Score',  markersize=8)
        ax.plot(years, precs, 's-', lw=2,   color='#3498db', label='Precision', markersize=7)
        ax.plot(years, recs,  '^-', lw=2,   color='#2ecc71', label='Recall',    markersize=7)
        ax.plot(years, aucs,  'D-', lw=2,   color='#9b59b6', label='AUC-ROC',   markersize=7)
        ax.axhline(y=0.5, color='red', linestyle='--', lw=1.2, alpha=0.7, label='0.5 baseline')
        ax.set_ylim(0, 1.05)
        ax.set_xticks(years)
        ax.set_xticklabels([str(y) for y in years], fontsize=11)
        ax.set_xlabel('Test Year', fontsize=12)
        ax.set_ylabel('Score',     fontsize=12)
        ax.set_title(f'Performance Trend Across Years\n{model_name}',
                     fontweight='bold', fontsize=13)
        ax.legend(fontsize=11); ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"    Saved f1_trend → {save_path}")

    @staticmethod
    def loss_curve_chart(yearly_metrics, model_name, save_path):
        years  = sorted(yearly_metrics.keys())
        losses = [1 - yearly_metrics[y]['accuracy'] for y in years]
        fig, ax = plt.subplots(figsize=(max(10, len(years)*1.2), 5))
        ax.plot(years, losses, 'o-', lw=2.5, color='#e74c3c',
                markersize=9, label='Classification Error (1 - Accuracy)')
        ax.fill_between(years, losses, alpha=0.15, color='#e74c3c')
        ax.axhline(y=0.5, color='gray', linestyle='--', lw=1.2, label='Random baseline (0.5)')
        ax.set_ylim(0, 0.75)
        ax.set_xticks(years)
        ax.set_xticklabels([str(y) for y in years], fontsize=11)
        ax.set_xlabel('Test Year (expanding train window)', fontsize=12)
        ax.set_ylabel('Classification Error', fontsize=12)
        ax.set_title(f'Error (Loss Proxy) Over Time\n{model_name}',
                     fontweight='bold', fontsize=13)
        ax.legend(fontsize=11); ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"    Saved loss_curve → {save_path}")

    @staticmethod
    def adaptive_comparison_chart(all_results, save_path):
        rows = []
        for model_id, data in all_results.items():
            agg = data['aggregated']
            rows.append({
                'Model':     data['model_name'].replace(' (Adaptive)', ''),
                'Accuracy':  agg.get('accuracy',  0),
                'Precision': agg.get('precision', 0),
                'Recall':    agg.get('recall',    0),
                'F1-Score':  agg.get('f1_score',  0),
            })
        df = pd.DataFrame(rows)
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Adaptive Models Comparison (Average across all years)',
                     fontsize=15, fontweight='bold')
        colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']
        for idx, metric in enumerate(['Accuracy', 'Precision', 'Recall', 'F1-Score']):
            ax = axes[idx // 2, idx % 2]
            bars = ax.bar(df['Model'], df[metric], color=colors[idx],
                          alpha=0.82, edgecolor='black')
            ax.set_title(metric, fontweight='bold', fontsize=12)
            ax.set_ylim(0, 1)
            ax.set_ylabel('Score')
            ax.tick_params(axis='x', rotation=15)
            ax.axhline(y=0.5, color='red', linestyle='--', lw=1, alpha=0.6)
            for bar in bars:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=11)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"  Saved adaptive_comparison → {save_path}")

    @staticmethod
    def static_vs_adaptive_chart(static_file, all_results, save_path):
        try:
            with open(static_file) as f:
                comp = json.load(f)
            static_models = comp.get('static_models', [])
        except Exception:
            logger.warning("Could not load static models for comparison chart.")
            return

        rows = []
        for m in static_models:
            rows.append({'Model': m['model'].replace(' (Static)', ''),
                         'Type': 'Static',
                         'F1-Score': m.get('f1_score', 0),
                         'Accuracy': m.get('accuracy', 0)})
        for model_id, data in all_results.items():
            agg = data['aggregated']
            rows.append({'Model': data['model_name'].replace(' (Adaptive)', ''),
                         'Type': 'Adaptive',
                         'F1-Score': agg.get('f1_score', 0),
                         'Accuracy': agg.get('accuracy', 0)})

        df      = pd.DataFrame(rows)
        models  = df['Model'].unique()
        palette = {'Static': '#3498db', 'Adaptive': '#e67e22'}

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle('Static (M1-M3)  vs  Adaptive (M4-M6)',
                     fontsize=14, fontweight='bold')

        for idx, metric in enumerate(['Accuracy', 'F1-Score']):
            ax    = axes[idx]
            x     = np.arange(len(models))
            width = 0.35
            for i, (mtype, color) in enumerate(palette.items()):
                vals = []
                for m in models:
                    sub = df[(df['Model'] == m) & (df['Type'] == mtype)][metric]
                    vals.append(float(sub.values[0]) if len(sub) > 0 else 0)
                bars = ax.bar(x + i*width - width/2, vals, width,
                              label=mtype, color=color, alpha=0.85, edgecolor='black')
                for bar in bars:
                    ax.text(bar.get_x() + bar.get_width()/2,
                            bar.get_height() + 0.005,
                            f'{bar.get_height():.3f}',
                            ha='center', va='bottom', fontsize=9)
            ax.set_xticks(x)
            ax.set_xticklabels(models, rotation=15, fontsize=10)
            ax.set_ylim(0, 1)
            ax.set_title(metric, fontweight='bold')
            ax.set_ylabel('Score')
            ax.axhline(y=0.5, color='red', linestyle='--', lw=1, alpha=0.5)
            ax.legend()

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"  Saved static_vs_adaptive → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main Trainer
# ─────────────────────────────────────────────────────────────────────────────

class AdaptiveTrainer:

    def __init__(self, config_name="development"):
        self.cfg          = config[config_name]
        self.results_dir  = os.path.join(self.cfg.BASE_DIR, "results")
        self.adaptive_dir = os.path.join(self.cfg.MODEL_DIR, "adaptive")
        self.plots_dir    = os.path.join(self.results_dir, "plots")
        os.makedirs(self.adaptive_dir, exist_ok=True)
        os.makedirs(self.results_dir,  exist_ok=True)
        os.makedirs(self.plots_dir,    exist_ok=True)
        self.charts = ChartMaker()

    def _load_processed_data(self):
        processed_file = os.path.join(self.cfg.PROCESSED_DATA_DIR, "features_engineered.csv")
        feature_file   = os.path.join(self.results_dir, "feature_columns.json")
        if not os.path.exists(processed_file):
            raise FileNotFoundError(f"Not found: {processed_file}\nRun train_all_models.py first.")
        if not os.path.exists(feature_file):
            raise FileNotFoundError(f"Not found: {feature_file}\nRun train_all_models.py first.")
        logger.info("Loading processed data …")
        df = pd.read_csv(processed_file, parse_dates=["Date"])
        with open(feature_file) as f:
            feature_cols = json.load(f)["features"]
        logger.info(f"Data: {len(df):,} rows | {len(feature_cols)} features | "
                    f"{df['Date'].min().date()} → {df['Date'].max().date()}")
        return df, feature_cols

    def _build_windows(self, df):
        years = sorted(df["Date"].dt.year.unique())
        logger.info(f"Available years in data: {years}")
        windows = []
        for i in range(1, len(years)):
            train_years = years[:i]
            test_year   = int(years[i])
            train_df = df[df["Date"].dt.year.isin(train_years)].copy()
            test_df  = df[df["Date"].dt.year == test_year].copy()
            if len(train_df) < 200 or len(test_df) < 20:
                logger.warning(f"Skipping {test_year}: train={len(train_df)}, test={len(test_df)}")
                continue
            windows.append({"test_year": test_year,
                             "train_end": train_df["Date"].max().strftime("%Y-%m-%d"),
                             "train_df":  train_df,
                             "test_df":   test_df})
            logger.info(f"  Window → test {test_year}: "
                        f"train {len(train_df):,} | test {len(test_df):,}")
        return windows

    def _train_model(self, model_id, model_name, builder_fn, windows, feature_cols):
        logger.info("=" * 60)
        logger.info(f"Training {model_id}: {model_name}")
        logger.info("=" * 60)

        model_plot_dir = os.path.join(self.plots_dir, "adaptive", model_id.lower())
        os.makedirs(model_plot_dir, exist_ok=True)

        yearly_metrics            = {}
        all_y_true, all_y_pred    = [], []
        all_y_proba               = []

        for window in windows:
            test_year = window["test_year"]
            train_df  = window["train_df"]
            test_df   = window["test_df"]
            logger.info(f"  Year {test_year} …")

            X_train = clean_features(train_df[feature_cols])
            y_train = train_df["target"]
            mask    = y_train.notna()
            X_train, y_train = X_train[mask], y_train[mask]

            if len(y_train.unique()) < 2:
                logger.warning(f"  Skipping {test_year}: only one class")
                continue

            model = builder_fn()
            model.fit(X_train, y_train)

            X_test = clean_features(test_df[feature_cols])
            y_test = test_df["target"].dropna()
            X_test = X_test.loc[y_test.index]

            y_pred  = model.predict(X_test)
            y_proba = model.predict_proba(X_test) if hasattr(model, "predict_proba") else None

            metrics = compute_metrics(y_test.values, y_pred, y_proba)
            yearly_metrics[test_year] = metrics

            auc_str = f"{metrics['auc_roc']:.4f}" if metrics['auc_roc'] is not None else "N/A"
            logger.info(f"    Acc={metrics['accuracy']:.4f} | P={metrics['precision']:.4f} | "
                        f"R={metrics['recall']:.4f} | F1={metrics['f1_score']:.4f} | AUC={auc_str}")

            all_y_true.extend(y_test.values.tolist())
            all_y_pred.extend(y_pred.tolist())
            if y_proba is not None:
                all_y_proba.extend(y_proba.tolist())

            save_path = os.path.join(self.adaptive_dir,
                                     f"{model_id.lower()}_{test_year}_model.pkl")
            joblib.dump({"model": model, "feature_names": feature_cols}, save_path)
            logger.info(f"    Saved model → {save_path}")

        if not yearly_metrics:
            return {}

        # ── Generate all charts ────────────────────────────────────────────
        logger.info(f"  Generating charts for {model_id} …")
        arr_true  = np.array(all_y_true)
        arr_pred  = np.array(all_y_pred)
        arr_proba = np.array(all_y_proba) if all_y_proba else None

        self.charts.confusion_matrix_chart(
            arr_true, arr_pred, model_name,
            os.path.join(model_plot_dir, "confusion_matrix.png"))

        if arr_proba is not None:
            self.charts.roc_curve_chart(
                arr_true, arr_proba, model_name,
                os.path.join(model_plot_dir, "roc_curve.png"))
            self.charts.prediction_distribution_chart(
                arr_true, arr_pred, arr_proba, model_name,
                os.path.join(model_plot_dir, "prediction_distribution.png"))

        self.charts.actual_vs_predicted_chart(
            arr_true, arr_pred, model_name,
            os.path.join(model_plot_dir, "actual_vs_predicted.png"))

        # Year-by-year charts (the new ones)
        self.charts.accuracy_per_year_chart(
            yearly_metrics, model_name,
            os.path.join(model_plot_dir, "accuracy_per_year.png"))
        self.charts.f1_trend_chart(
            yearly_metrics, model_name,
            os.path.join(model_plot_dir, "f1_trend.png"))
        self.charts.loss_curve_chart(
            yearly_metrics, model_name,
            os.path.join(model_plot_dir, "loss_curve.png"))

        return yearly_metrics

    @staticmethod
    def _aggregate(yearly_metrics):
        if not yearly_metrics:
            return {}
        vals = list(yearly_metrics.values())
        return {
            "accuracy":  float(np.mean([m["accuracy"]  for m in vals])),
            "precision": float(np.mean([m["precision"] for m in vals])),
            "recall":    float(np.mean([m["recall"]    for m in vals])),
            "f1_score":  float(np.mean([m["f1_score"]  for m in vals])),
            "auc_roc":   float(np.mean([m["auc_roc"] for m in vals
                                        if m["auc_roc"] is not None]) or 0),
        }

    def run(self):
        logger.info("🚀 ADAPTIVE TRAINING PIPELINE STARTED")
        start = datetime.now()

        df, feature_cols = self._load_processed_data()
        windows          = self._build_windows(df)
        if not windows:
            logger.error("No valid windows found.")
            return False

        all_results = {}

        for model_id, (model_name, builder_fn) in MODEL_BUILDERS.items():
            yearly_metrics = self._train_model(
                model_id, model_name, builder_fn, windows, feature_cols)
            aggregated = self._aggregate(yearly_metrics)

            # Strip numpy arrays before JSON serialisation
            yearly_clean = {
                yr: {k: v for k, v in m.items()
                     if k not in ('y_pred', 'y_true', 'y_proba')}
                for yr, m in yearly_metrics.items()
            }

            all_results[model_id] = {
                "model_id":       model_id,
                "model_name":     model_name,
                "type":           "adaptive",
                "yearly_metrics": yearly_clean,
                "aggregated":     aggregated,
                "plots": {
                    "confusion_matrix":        f"plots/adaptive/{model_id.lower()}/confusion_matrix.png",
                    "roc_curve":               f"plots/adaptive/{model_id.lower()}/roc_curve.png",
                    "prediction_distribution": f"plots/adaptive/{model_id.lower()}/prediction_distribution.png",
                    "actual_vs_predicted":     f"plots/adaptive/{model_id.lower()}/actual_vs_predicted.png",
                    "accuracy_per_year":       f"plots/adaptive/{model_id.lower()}/accuracy_per_year.png",
                    "f1_trend":                f"plots/adaptive/{model_id.lower()}/f1_trend.png",
                    "loss_curve":              f"plots/adaptive/{model_id.lower()}/loss_curve.png",
                }
            }
            logger.info(f"\n  ✅ {model_id} overall F1: {aggregated.get('f1_score', 0):.4f}")

        # Combined charts
        logger.info("\n  Generating combined charts …")
        self.charts.adaptive_comparison_chart(
            all_results,
            os.path.join(self.plots_dir, "adaptive_comparison.png"))
        self.charts.static_vs_adaptive_chart(
            os.path.join(self.results_dir, "model_comparison.json"),
            all_results,
            os.path.join(self.plots_dir, "static_vs_adaptive.png"))

        # Save JSON
        output_file = os.path.join(self.results_dir, "adaptive_results.json")
        with open(output_file, "w") as f:
            json.dump({"timestamp": datetime.now().isoformat(), "models": all_results},
                      f, indent=2)
        logger.info(f"\n📄 Results saved → {output_file}")

        self._update_comparison(all_results)
        self._print_summary(all_results)
        logger.info(f"\n✅ DONE  (took {datetime.now() - start})")
        logger.info(f"📁 Charts in: {os.path.join(self.plots_dir, 'adaptive')}")
        return True

    def _update_comparison(self, adaptive_results):
        comparison_file = os.path.join(self.results_dir, "model_comparison.json")
        if not os.path.exists(comparison_file):
            return
        with open(comparison_file) as f:
            comparison = json.load(f)
        adaptive_list = []
        for model_id, data in adaptive_results.items():
            agg = data["aggregated"]
            adaptive_list.append({
                "model":     data["model_name"],
                "model_id":  model_id,
                "type":      "adaptive",
                "accuracy":  agg.get("accuracy",  0),
                "precision": agg.get("precision", 0),
                "recall":    agg.get("recall",    0),
                "f1_score":  agg.get("f1_score",  0),
                "auc_roc":   agg.get("auc_roc",   None),
                "plots":     data.get("plots",    {}),
            })
        comparison["adaptive_models"] = adaptive_list
        if adaptive_list:
            best = max(adaptive_list, key=lambda x: x["f1_score"])
            comparison["summary"]["adaptive_avg_f1"] = float(
                np.mean([m["f1_score"] for m in adaptive_list]))
            comparison["summary"]["best_adaptive"] = best
        with open(comparison_file, "w") as f:
            json.dump(comparison, f, indent=2)
        logger.info("✅ model_comparison.json updated")

    def _print_summary(self, all_results):
        logger.info("\n" + "=" * 72)
        logger.info("  ADAPTIVE TRAINING SUMMARY")
        logger.info("=" * 72)
        logger.info(f"  {'Model':<38} {'Acc':>6} {'Prec':>6} {'Rec':>6} "
                    f"{'F1':>6} {'AUC':>6}")
        logger.info("  " + "-" * 70)
        for model_id, data in all_results.items():
            agg = data["aggregated"]
            logger.info(
                f"  {data['model_name']:<38} "
                f"{agg.get('accuracy',0):>6.4f} "
                f"{agg.get('precision',0):>6.4f} "
                f"{agg.get('recall',0):>6.4f} "
                f"{agg.get('f1_score',0):>6.4f} "
                f"{agg.get('auc_roc',0):>6.4f}"
            )
        logger.info("=" * 72)


if __name__ == "__main__":
    trainer = AdaptiveTrainer("development")
    success = trainer.run()
    sys.exit(0 if success else 1)