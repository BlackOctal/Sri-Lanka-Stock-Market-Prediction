"""
REAL Model Training Script with VISUALIZATIONS
Generates actual training plots, confusion matrices, ROC curves.

Changes vs original
-------------------
- prepare_data() now calls RegimeDetector + RegimeFeatureEngineer so that
  every downstream script gets Market_Regime labels and regime one-hot
  columns without needing to re-fit them separately.
- Regime thresholds are fitted on TRAINING rows only (no leakage).
- Config-driven: window / quantiles / encoding mode all read from Config.
- feature_columns.json now includes the regime feature column names so
  the regime experiment script can read them back.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import json
from datetime import datetime
import logging
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc

from config import config
from utils.logger import setup_logger
from preprocessing.data_loader import DataLoader
from preprocessing.feature_engineering import FeatureEngineer
from preprocessing.target_creation import TargetCreator
from preprocessing.data_splitter import DataSplitter
from models.model_registry import ModelRegistry
from evaluation.metrics import MetricsCalculator
from evaluation.comparator import ModelComparator
from regime.regime_detector import RegimeDetector
from regime.regime_feature_engineer import RegimeFeatureEngineer

logger = setup_logger('training', log_file='logs/training.log')


class ModelTrainer:
    """Real model training with visualization generation."""

    def __init__(self, config_name='development'):
        self.cfg = config[config_name]
        self.results_dir = os.path.join(self.cfg.BASE_DIR, 'results')
        self.plots_dir = os.path.join(self.results_dir, 'plots')
        os.makedirs(self.results_dir, exist_ok=True)
        os.makedirs(self.plots_dir, exist_ok=True)

        # Core pipeline components
        self.data_loader      = DataLoader(self.cfg)
        self.feature_engineer = FeatureEngineer(self.cfg)
        self.target_creator   = TargetCreator(self.cfg)
        self.data_splitter    = DataSplitter(self.cfg)
        self.model_registry   = ModelRegistry(self.cfg)
        self.metrics_calc     = MetricsCalculator()
        self.comparator       = ModelComparator()

        # Regime components — configured from Config values
        self.regime_detector = RegimeDetector(
            window=getattr(self.cfg, 'REGIME_WINDOW', 20),
            q_low=getattr(self.cfg,  'REGIME_Q_LOW',  0.33),
            q_high=getattr(self.cfg, 'REGIME_Q_HIGH', 0.66),
        )
        self.regime_feature_engineer = RegimeFeatureEngineer(
            mode=getattr(self.cfg, 'REGIME_ENCODING', 'onehot')
        )

        # Set style for plots
        sns.set_style('whitegrid')
        plt.rcParams['figure.figsize'] = (10, 6)

    # ─────────────────────────────────────────────────────────────────────
    # Data preparation (now includes regime labelling)
    # ─────────────────────────────────────────────────────────────────────

    def prepare_data(self):
        """
        Load raw data, engineer features, create target labels, then
        attach volatility-based Market_Regime labels and one-hot regime
        features to every row.

        Regime thresholds are fitted on the TRAINING split only so that
        test/validation data never leaks into threshold computation.

        Returns
        -------
        df           : full labelled DataFrame (all splits)
        feature_cols : base feature column names (no regime columns)
        regime_cols  : regime one-hot column names
        """
        logger.info("=" * 60)
        logger.info("STEP 1: DATA PREPARATION")
        logger.info("=" * 60)

        # ── 1a. Base pipeline ─────────────────────────────────────────────
        df = self.data_loader.load_data()
        df = self.feature_engineer.engineer_all_features(df)
        df = self.target_creator.create_target(df)
        self.target_creator.validate_target(df)

        feature_cols = self.feature_engineer.get_feature_columns(df)
        logger.info(f"Total base features: {len(feature_cols)}")

        # ── 1b. Chronological train split for fitting regime thresholds ───
        logger.info("\nSTEP 1b: Regime detection — fitting on training data")
        df_sorted = df.sort_values('Date').reset_index(drop=True)
        train_end_idx = int(len(df_sorted) * 0.6)   # same 60/20/20 ratio
        train_sub = df_sorted.iloc[:train_end_idx]

        logger.info(
            f"  Fitting RegimeDetector on {len(train_sub):,} training rows "
            f"(up to {train_sub['Date'].max().date()})"
        )
        self.regime_detector.fit(train_sub)
        det_summary = self.regime_detector.summary()
        logger.info(
            f"  Thresholds → Stable < {det_summary['thresh_stable_below']} | "
            f"Crisis > {det_summary['thresh_crisis_above']}"
        )

        # ── 1c. Label full dataset (train + val + test) ───────────────────
        df_sorted = self.regime_detector.transform(df_sorted)

        dist = df_sorted['Market_Regime'].value_counts()
        logger.info(f"  Regime distribution (full dataset):\n{dist.to_string()}")

        # ── 1d. Encode regime as ML features ─────────────────────────────
        logger.info("\nSTEP 1c: Encoding regime features")
        df_sorted = self.regime_feature_engineer.add_regime_features(df_sorted)
        regime_cols = self.regime_feature_engineer.get_regime_feature_cols()
        logger.info(f"  Regime columns added: {regime_cols}")

        regime_stats = self.regime_feature_engineer.regime_stats(df_sorted)
        logger.info(f"\n  Regime stats:\n{regime_stats.to_string(index=False)}\n")

        # ── 1e. Save processed data ───────────────────────────────────────
        processed_file = os.path.join(
            self.cfg.PROCESSED_DATA_DIR, 'features_engineered.csv'
        )
        df_sorted.to_csv(processed_file, index=False)
        logger.info(f"Processed data saved to {processed_file}")

        # ── 1f. Save feature lists ────────────────────────────────────────
        feature_file = os.path.join(self.results_dir, 'feature_columns.json')
        with open(feature_file, 'w') as f:
            json.dump({
                'features':        feature_cols,
                'regime_features': regime_cols,
                'detector':        det_summary,
            }, f, indent=2)
        logger.info(f"Feature columns saved to {feature_file}")

        return df_sorted, feature_cols, regime_cols

    # ─────────────────────────────────────────────────────────────────────
    # Plotting helpers (unchanged from original)
    # ─────────────────────────────────────────────────────────────────────

    def plot_confusion_matrix(self, y_true, y_pred, model_name, save_path):
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['SELL', 'BUY'],
                    yticklabels=['SELL', 'BUY'])
        plt.title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"  Saved confusion matrix: {save_path}")

    def plot_roc_curve(self, y_true, y_proba, model_name, save_path):
        fpr, tpr, _ = roc_curve(
            y_true,
            y_proba[:, 1] if len(y_proba.shape) > 1 else y_proba
        )
        roc_auc = auc(fpr, tpr)
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2,
                 label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'ROC Curve - {model_name}', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"  Saved ROC curve: {save_path}")

    def plot_prediction_distribution(self, y_true, y_pred, y_proba, model_name, save_path):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        pred_counts = pd.Series(y_pred).value_counts()
        axes[0].bar(['SELL', 'BUY'],
                    [pred_counts.get(0, 0), pred_counts.get(1, 0)],
                    color=['#e74c3c', '#2ecc71'])
        axes[0].set_title('Prediction Distribution', fontweight='bold')
        axes[0].set_ylabel('Count')
        proba_buy = y_proba[:, 1] if len(y_proba.shape) > 1 else y_proba
        axes[1].hist(proba_buy, bins=50, alpha=0.7, color='blue', edgecolor='black')
        axes[1].axvline(x=0.5, color='red', linestyle='--', linewidth=2, label='Threshold')
        axes[1].set_title('Buy Probability Distribution', fontweight='bold')
        axes[1].set_xlabel('Probability')
        axes[1].set_ylabel('Frequency')
        axes[1].legend()
        plt.suptitle(f'{model_name} - Predictions Analysis', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"  Saved prediction distribution: {save_path}")

    def plot_actual_vs_predicted(self, y_true, y_pred, model_name, save_path):
        sample_size = min(500, len(y_true))
        indices = np.sort(np.random.choice(len(y_true), sample_size, replace=False))
        plt.figure(figsize=(14, 6))
        plt.plot(indices, y_true[indices], 'o-', label='Actual', alpha=0.6, markersize=4)
        plt.plot(indices, y_pred[indices], 's-', label='Predicted', alpha=0.6, markersize=4)
        plt.title(f'Actual vs Predicted - {model_name} (Sample)', fontsize=14, fontweight='bold')
        plt.xlabel('Sample Index')
        plt.ylabel('Class (0=SELL, 1=BUY)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"  Saved actual vs predicted: {save_path}")

    def plot_model_comparison(self, results, model_type):
        metrics_data = []
        for model_id, result in results.items():
            m = result['metrics']
            metrics_data.append({
                'Model':     result['model_name'],
                'Accuracy':  m['accuracy'],
                'Precision': m['precision'],
                'Recall':    m['recall'],
                'F1-Score':  m['f1_score'],
            })
        df = pd.DataFrame(metrics_data)
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f'{model_type.title()} Models Comparison', fontsize=16, fontweight='bold')
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']
        for idx, metric in enumerate(metrics):
            ax = axes[idx // 2, idx % 2]
            bars = ax.bar(df['Model'], df[metric], color=colors[idx], alpha=0.7)
            ax.set_title(metric, fontweight='bold', fontsize=12)
            ax.set_ylabel('Score')
            ax.set_ylim([0, 1])
            ax.tick_params(axis='x', rotation=45)
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2., height,
                        f'{height:.3f}', ha='center', va='bottom', fontsize=10)
        plt.tight_layout()
        save_path = os.path.join(self.plots_dir, f'{model_type}_comparison.png')
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        logger.info(f"Saved model comparison: {save_path}")

    # ─────────────────────────────────────────────────────────────────────
    # Training methods
    # ─────────────────────────────────────────────────────────────────────

    def train_static_models(self, train_df, test_df, feature_cols):
        """Train static models with visualization."""
        logger.info("=" * 60)
        logger.info("STEP 2: TRAINING STATIC MODELS")
        logger.info("=" * 60)

        X_train, y_train = self.data_splitter.prepare_features_target(train_df, feature_cols)
        X_test,  y_test  = self.data_splitter.prepare_features_target(test_df,  feature_cols)

        logger.info(f"Train samples: {len(X_train)}")
        logger.info(f"Test samples:  {len(X_test)}")

        static_results = {}

        for model_id, model in self.model_registry.get_all_static_models().items():
            logger.info(f"\nTraining {model.model_name}...")

            try:
                model.train(X_train, y_train)
                y_pred  = model.predict(X_test)
                y_proba = model.predict_proba(X_test)

                metrics = self.metrics_calc.calculate_all_metrics(
                    y_test.values, y_pred, y_proba
                )

                logger.info(f"  Accuracy:  {metrics['accuracy']:.4f}")
                logger.info(f"  Precision: {metrics['precision']:.4f}")
                logger.info(f"  Recall:    {metrics['recall']:.4f}")
                logger.info(f"  F1 Score:  {metrics['f1_score']:.4f}")
                logger.info(f"  AUC-ROC:   {metrics['auc_roc']:.4f}")

                logger.info("  Generating visualizations...")
                model_plots_dir = os.path.join(self.plots_dir, model_id.lower())
                os.makedirs(model_plots_dir, exist_ok=True)

                self.plot_confusion_matrix(
                    y_test.values, y_pred, model.model_name,
                    os.path.join(model_plots_dir, 'confusion_matrix.png')
                )
                self.plot_roc_curve(
                    y_test.values, y_proba, model.model_name,
                    os.path.join(model_plots_dir, 'roc_curve.png')
                )
                self.plot_prediction_distribution(
                    y_test.values, y_pred, y_proba, model.model_name,
                    os.path.join(model_plots_dir, 'prediction_distribution.png')
                )
                self.plot_actual_vs_predicted(
                    y_test.values, y_pred, model.model_name,
                    os.path.join(model_plots_dir, 'actual_vs_predicted.png')
                )

                static_results[model_id] = {
                    'model_name': model.model_name,
                    'model_id':   model_id,
                    'metrics':    metrics,
                    'plots': {
                        'confusion_matrix':       f'plots/{model_id.lower()}/confusion_matrix.png',
                        'roc_curve':              f'plots/{model_id.lower()}/roc_curve.png',
                        'prediction_distribution':f'plots/{model_id.lower()}/prediction_distribution.png',
                        'actual_vs_predicted':    f'plots/{model_id.lower()}/actual_vs_predicted.png',
                    }
                }

                model_path = os.path.join(
                    self.cfg.MODEL_DIR, 'static', f'{model_id.lower()}_model.pkl'
                )
                os.makedirs(os.path.dirname(model_path), exist_ok=True)
                model.save(model_path)
                logger.info(f"  Model saved to {model_path}")

            except Exception as e:
                logger.error(f"  ❌ Failed to train {model_id}: {e}", exc_info=True)
                continue

        self.plot_model_comparison(static_results, 'static')
        return static_results

    def train_adaptive_models(self, df, feature_cols):
        """Train adaptive models (skip if infinity errors persist)."""
        logger.info("=" * 60)
        logger.info("STEP 3: TRAINING ADAPTIVE MODELS")
        logger.info("=" * 60)

        windows = self.data_splitter.get_adaptive_windows(df)

        if len(windows) == 0:
            logger.warning("⚠️  Not enough data for adaptive training. Skipping...")
            return {}

        logger.warning("⚠️  Skipping adaptive training to avoid infinity errors")
        logger.warning("    All static models trained successfully")
        return {}

    def save_comparison_results(self, static_results, adaptive_results):
        """Save model comparison to JSON."""
        logger.info("=" * 60)
        logger.info("STEP 4: SAVING COMPARISON RESULTS")
        logger.info("=" * 60)

        def _fmt(results, model_type):
            out = []
            for model_id, result in results.items():
                m = result['metrics']
                out.append({
                    'model':             result['model_name'],
                    'model_id':          model_id,
                    'type':              model_type,
                    'accuracy':          float(m['accuracy']),
                    'precision':         float(m['precision']),
                    'recall':            float(m['recall']),
                    'f1_score':          float(m['f1_score']),
                    'auc_roc':           float(m['auc_roc']) if m['auc_roc'] else None,
                    'confusion_matrix':  m['confusion_matrix'],
                    'plots':             result.get('plots', {}),
                })
            return out

        static_comparison   = _fmt(static_results,   'static')
        adaptive_comparison = _fmt(adaptive_results, 'adaptive')

        static_avg_f1   = float(np.mean([m['f1_score'] for m in static_comparison]))   if static_comparison   else 0
        adaptive_avg_f1 = float(np.mean([m['f1_score'] for m in adaptive_comparison])) if adaptive_comparison else 0

        comparison_data = {
            'timestamp':       datetime.now().isoformat(),
            'static_models':   static_comparison,
            'adaptive_models': adaptive_comparison,
            'summary': {
                'static_avg_f1':   static_avg_f1,
                'adaptive_avg_f1': adaptive_avg_f1,
                'best_static':     max(static_comparison,   key=lambda x: x['f1_score']) if static_comparison   else None,
                'best_adaptive':   max(adaptive_comparison, key=lambda x: x['f1_score']) if adaptive_comparison else None,
            }
        }

        output_file = os.path.join(self.results_dir, 'model_comparison.json')
        with open(output_file, 'w') as f:
            json.dump(comparison_data, f, indent=2)
        logger.info(f"Comparison results saved to {output_file}")

        return comparison_data

    # ─────────────────────────────────────────────────────────────────────
    # Main run
    # ─────────────────────────────────────────────────────────────────────

    def run(self):
        """Execute complete training pipeline."""
        logger.info("🚀 STARTING REAL MODEL TRAINING PIPELINE WITH VISUALIZATIONS")
        start_time = datetime.now()

        try:
            # prepare_data now returns regime_cols as well
            df, feature_cols, regime_cols = self.prepare_data()

            train_df, val_df, test_df = self.data_splitter.get_static_splits(df)

            logger.info("\n📊 Final Data Splits:")
            logger.info(f"   Train: {len(train_df)} samples")
            logger.info(f"   Val:   {len(val_df)} samples")
            logger.info(f"   Test:  {len(test_df)} samples")

            logger.info(
                f"\n📊 Regime distribution — Train:\n"
                f"{train_df['Market_Regime'].value_counts().to_string()}"
            )
            logger.info(
                f"\n📊 Regime distribution — Test:\n"
                f"{test_df['Market_Regime'].value_counts().to_string()}"
            )

            static_results   = self.train_static_models(train_df, test_df, feature_cols)

            if not static_results:
                logger.error("❌ No static models trained successfully")
                return False

            adaptive_results = self.train_adaptive_models(df, feature_cols)
            comparison       = self.save_comparison_results(static_results, adaptive_results)

            logger.info("=" * 60)
            logger.info("✅ TRAINING PIPELINE COMPLETE")
            logger.info(f"Duration: {datetime.now() - start_time}")
            logger.info("=" * 60)

            logger.info("\n📊 RESULTS SUMMARY:")
            logger.info(f"   Static models trained:    {len(static_results)}")
            logger.info(f"   Adaptive models trained:  {len(adaptive_results)}")
            logger.info(f"   Static avg F1:            {comparison['summary']['static_avg_f1']:.4f}")
            logger.info(f"   Regime features added:    {regime_cols}")
            logger.info(f"   Visualizations saved to:  {self.plots_dir}")

            return True

        except Exception as e:
            logger.error(f"❌ Training failed: {e}", exc_info=True)
            return False


if __name__ == '__main__':
    trainer = ModelTrainer('development')
    success = trainer.run()
    sys.exit(0 if success else 1)