"""
Regime Experiment API Routes
=============================
Exposes regime experiment results via Flask endpoints.

Endpoints:
  GET  /api/regime/comparison          → full comparison table (all modes)
  GET  /api/regime/summary             → key findings + best model per regime
  GET  /api/regime/breakdown           → per-regime F1 pivot table
  GET  /api/regime/feature-importance  → top features per regime
  GET  /api/regime/plots               → list of available chart filenames

Wire into app.py:
    from api.regime_routes import regime_bp, init_regime_routes
    init_regime_routes(cfg)
    app.register_blueprint(regime_bp, url_prefix='/api/regime')
"""

from flask import Blueprint, jsonify, send_file, request
import json
import os
import logging
import pandas as pd

logger = logging.getLogger(__name__)

regime_bp = Blueprint("regime", __name__)

# Injected by init_regime_routes()
_config = None


def init_regime_routes(cfg):
    """Call this from app.py to inject config."""
    global _config
    _config = cfg


def _regime_dir() -> str:
    return os.path.join(_config.BASE_DIR, "results", "regime_experiment")


# ─────────────────────────────────────────────────────────────────────────────
# GET /api/regime/comparison
# ─────────────────────────────────────────────────────────────────────────────

@regime_bp.route("/comparison", methods=["GET"])
def get_comparison():
    """
    Return the full regime comparison table as JSON.

    Query params:
      ?regime=Crisis          filter by regime (Stable/Recovery/Crisis/ALL)
      ?experiment=baseline    filter by experiment type
      ?sort=f1_score          sort column (default: f1_score)
    """
    try:
        path = os.path.join(_regime_dir(), "regime_comparison.json")
        if not os.path.exists(path):
            return jsonify({
                "status": "error",
                "message": "Regime experiment not run yet. Run scripts/run_regime_experiment.py"
            }), 404

        with open(path) as f:
            data = json.load(f)

        # Apply optional filters
        regime_filter = request.args.get("regime")
        exp_filter    = request.args.get("experiment")
        sort_col      = request.args.get("sort", "f1_score")

        df = pd.DataFrame(data)

        if regime_filter:
            df = df[df["Regime"].str.lower() == regime_filter.lower()]
        if exp_filter:
            df = df[df["Experiment"].str.lower().str.contains(exp_filter.lower())]
        if sort_col in df.columns:
            df = df.sort_values(sort_col, ascending=False)

        return jsonify({
            "status":  "success",
            "count":   len(df),
            "filters": {"regime": regime_filter, "experiment": exp_filter},
            "data":    df.to_dict("records"),
        }), 200

    except Exception as e:
        logger.error(f"get_comparison error: {e}", exc_info=True)
        return jsonify({"status": "error", "message": str(e)}), 500


# ─────────────────────────────────────────────────────────────────────────────
# GET /api/regime/summary
# ─────────────────────────────────────────────────────────────────────────────

@regime_bp.route("/summary", methods=["GET"])
def get_summary():
    """
    Return key findings: best model overall, best per regime,
    and whether regime features improve over baseline.
    """
    try:
        path = os.path.join(_regime_dir(), "regime_comparison.json")
        if not os.path.exists(path):
            return jsonify({
                "status": "error",
                "message": "Regime experiment not run yet."
            }), 404

        with open(path) as f:
            data = json.load(f)

        df    = pd.DataFrame(data).dropna(subset=["f1_score"])
        df["f1_score"] = pd.to_numeric(df["f1_score"], errors="coerce")
        df    = df.dropna(subset=["f1_score"])

        # Best overall
        best_overall = df.loc[df["f1_score"].idxmax()].to_dict()

        # Best per regime
        best_per_regime = {}
        for regime in ["Stable", "Recovery", "Crisis", "ALL"]:
            sub = df[df["Regime"] == regime]
            if len(sub) > 0:
                best_per_regime[regime] = sub.loc[sub["f1_score"].idxmax()].to_dict()

        # Baseline vs global+regime comparison
        baseline_f1 = df[
            df["Experiment"] == "Baseline (no regime)"
        ]["f1_score"].mean()

        regime_f1 = df[
            df["Experiment"] == "Global + regime features"
        ]["f1_score"].mean()

        improvement_pct = (
            ((regime_f1 - baseline_f1) / baseline_f1 * 100)
            if baseline_f1 > 0 else 0
        )

        # Best experiment mode overall (by avg F1)
        exp_avg = (
            df.groupby("Experiment")["f1_score"]
            .mean()
            .sort_values(ascending=False)
            .reset_index()
            .rename(columns={"f1_score": "avg_f1"})
            .to_dict("records")
        )

        return jsonify({
            "status": "success",
            "summary": {
                "best_overall":          best_overall,
                "best_per_regime":       best_per_regime,
                "baseline_avg_f1":       round(float(baseline_f1), 4),
                "global_regime_avg_f1":  round(float(regime_f1), 4),
                "regime_improvement_pct":round(float(improvement_pct), 2),
                "regime_helps":          improvement_pct > 0,
                "experiment_ranking":    exp_avg,
            }
        }), 200

    except Exception as e:
        logger.error(f"get_summary error: {e}", exc_info=True)
        return jsonify({"status": "error", "message": str(e)}), 500


# ─────────────────────────────────────────────────────────────────────────────
# GET /api/regime/breakdown
# ─────────────────────────────────────────────────────────────────────────────

@regime_bp.route("/breakdown", methods=["GET"])
def get_breakdown():
    """Return per-regime F1 pivot table."""
    try:
        path = os.path.join(_regime_dir(), "regime_breakdown.csv")
        if not os.path.exists(path):
            return jsonify({
                "status":  "error",
                "message": "Breakdown data not found. Run regime experiment first."
            }), 404

        df = pd.read_csv(path)
        return jsonify({
            "status": "success",
            "data":   df.fillna(0).to_dict("records"),
        }), 200

    except Exception as e:
        logger.error(f"get_breakdown error: {e}", exc_info=True)
        return jsonify({"status": "error", "message": str(e)}), 500


# ─────────────────────────────────────────────────────────────────────────────
# GET /api/regime/feature-importance
# ─────────────────────────────────────────────────────────────────────────────

@regime_bp.route("/feature-importance", methods=["GET"])
def get_feature_importance():
    """
    Return top feature importances per regime.

    Query params:
      ?regime=Crisis   return only one regime (default: all three)
      ?top=15          how many features to return (default: 15)
    """
    try:
        regime_filter = request.args.get("regime")
        top_n         = int(request.args.get("top", 15))

        regimes = (
            [regime_filter.capitalize()] if regime_filter
            else ["Stable", "Recovery", "Crisis"]
        )

        result = {}
        for regime in regimes:
            fp = os.path.join(
                _regime_dir(),
                f"feature_importance_{regime.lower()}.csv"
            )
            if os.path.exists(fp):
                df = pd.read_csv(fp).head(top_n)
                result[regime] = df.to_dict("records")
            else:
                result[regime] = None

        if not any(v is not None for v in result.values()):
            return jsonify({
                "status":  "error",
                "message": "Feature importance files not found. Run regime experiment first."
            }), 404

        return jsonify({
            "status": "success",
            "top_n":  top_n,
            "data":   result,
        }), 200

    except Exception as e:
        logger.error(f"get_feature_importance error: {e}", exc_info=True)
        return jsonify({"status": "error", "message": str(e)}), 500


# ─────────────────────────────────────────────────────────────────────────────
# GET /api/regime/plots
# ─────────────────────────────────────────────────────────────────────────────

@regime_bp.route("/plots", methods=["GET"])
def list_plots():
    """List all available regime chart filenames."""
    try:
        plots_dir = os.path.join(_regime_dir(), "plots")
        if not os.path.isdir(plots_dir):
            return jsonify({
                "status":  "error",
                "message": "No plots found. Run scripts/plot_regime_results.py first."
            }), 404

        files = [
            {
                "filename": f,
                "path":     f"results/regime_experiment/plots/{f}",
                "size_kb":  os.path.getsize(os.path.join(plots_dir, f)) // 1024,
            }
            for f in sorted(os.listdir(plots_dir))
            if f.endswith(".png")
        ]

        return jsonify({
            "status": "success",
            "count":  len(files),
            "plots":  files,
        }), 200

    except Exception as e:
        logger.error(f"list_plots error: {e}", exc_info=True)
        return jsonify({"status": "error", "message": str(e)}), 500