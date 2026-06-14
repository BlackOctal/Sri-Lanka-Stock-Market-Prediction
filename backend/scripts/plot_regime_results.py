"""
Regime Experiment — Visualization Script
=========================================
Generates publication-quality charts from regime experiment results.

Charts produced (saved to results/regime_experiment/plots/):
  1. regime_f1_comparison.png     — grouped bar chart: all modes × all models
  2. regime_heatmap.png           — F1 heatmap: Experiment × Regime
  3. regime_vs_baseline.png       — delta chart: how much each mode beats baseline
  4. per_regime_best_models.png   — best model per regime (Stable/Recovery/Crisis)
  5. feature_importance_grid.png  — top-10 features side by side for all 3 regimes
  6. crisis_deep_dive.png         — all metrics for Crisis regime across all models

Run from backend/:
    python scripts/plot_regime_results.py
"""

import sys, os
_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REGIME_DIR  = os.path.join(_BACKEND_DIR, "regime")
sys.path.insert(0, _REGIME_DIR)
sys.path.insert(0, _BACKEND_DIR)

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
RESULTS_DIR = os.path.join(_BACKEND_DIR, "results", "regime_experiment")
PLOTS_DIR   = os.path.join(RESULTS_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# ── Style ─────────────────────────────────────────────────────────────────────
sns.set_style("whitegrid")
plt.rcParams.update({
    "figure.dpi":       150,
    "font.family":      "DejaVu Sans",
    "axes.titlesize":   13,
    "axes.titleweight": "bold",
    "axes.labelsize":   11,
    "xtick.labelsize":  10,
    "ytick.labelsize":  10,
    "legend.fontsize":  10,
})

PALETTE = {
    "LogisticRegression": "#3498db",
    "RandomForest":        "#e67e22",
    "GradientBoosting":    "#2ecc71",
}
REGIME_COLORS = {
    "Stable":   "#27ae60",
    "Recovery": "#f39c12",
    "Crisis":   "#e74c3c",
    "ALL":      "#8e44ad",
}
EXP_COLORS = [
    "#2c3e50", "#2980b9", "#27ae60",
    "#e67e22", "#8e44ad",
]

MODEL_SHORT = {
    "LogisticRegression": "LR",
    "RandomForest":        "RF",
    "GradientBoosting":    "GB",
}


# ─────────────────────────────────────────────────────────────────────────────
# Load data
# ─────────────────────────────────────────────────────────────────────────────

def load_data():
    csv_path = os.path.join(RESULTS_DIR, "regime_comparison.csv")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"regime_comparison.csv not found at {csv_path}\n"
            "Run scripts/run_regime_experiment.py first."
        )
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} rows from regime_comparison.csv")
    return df


def load_feature_importance():
    fis = {}
    for regime in ["stable", "recovery", "crisis"]:
        fp = os.path.join(RESULTS_DIR, f"feature_importance_{regime}.csv")
        if os.path.exists(fp):
            fis[regime.capitalize()] = pd.read_csv(fp)
    return fis


# ─────────────────────────────────────────────────────────────────────────────
# Chart 1 — F1 Comparison: all experiments × all models
# ─────────────────────────────────────────────────────────────────────────────

def plot_f1_comparison(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(18, 7), sharey=True)
    fig.suptitle(
        "F1-Score Across All Experiment Modes\n(higher is better)",
        fontsize=15, fontweight="bold", y=1.01
    )

    experiments = df["Experiment"].unique()
    x = np.arange(len(experiments))
    models = ["LogisticRegression", "RandomForest", "GradientBoosting"]
    width = 0.25

    for ax_idx, regime in enumerate(["ALL", "Stable", "Crisis"]):
        ax = axes[ax_idx]
        sub = df[df["Regime"] == regime].dropna(subset=["f1_score"])

        for i, model in enumerate(models):
            vals = []
            for exp in experiments:
                row = sub[(sub["Experiment"] == exp) & (sub["Model"] == model)]
                vals.append(float(row["f1_score"].values[0]) if len(row) > 0 else 0)

            bars = ax.bar(
                x + i * width - width,
                vals, width,
                label=MODEL_SHORT[model],
                color=PALETTE[model],
                alpha=0.85, edgecolor="white", linewidth=0.5
            )
            for bar, val in zip(bars, vals):
                if val > 0:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.005,
                        f"{val:.3f}", ha="center", va="bottom",
                        fontsize=7.5, fontweight="bold"
                    )

        title_color = REGIME_COLORS.get(regime, "#2c3e50")
        ax.set_title(
            f"Regime: {regime}",
            fontweight="bold", color=title_color, fontsize=12
        )
        ax.set_xticks(x)
        short_labels = [e.replace(" (no regime)", "\n(no regime)")
                         .replace(" features", "\nfeatures")
                         .replace(" static", "\nstatic")
                         .replace(" adaptive", "\nadaptive")
                        for e in experiments]
        ax.set_xticklabels(short_labels, fontsize=8.5)
        ax.set_ylim(0, 0.80)
        ax.set_ylabel("F1-Score" if ax_idx == 0 else "")
        ax.axhline(y=0.5, color="red", linestyle="--", lw=1, alpha=0.4, label="0.5 baseline")
        ax.grid(True, axis="y", alpha=0.3)
        if ax_idx == 0:
            ax.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "regime_f1_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Chart 2 — F1 Heatmap: Experiment × Regime
# ─────────────────────────────────────────────────────────────────────────────

def plot_f1_heatmap(df: pd.DataFrame):
    # Best F1 per (Experiment, Regime) — pick best model
    pivot = (
        df.dropna(subset=["f1_score"])
        .groupby(["Experiment", "Regime"])["f1_score"]
        .max()
        .unstack("Regime")
        .fillna(0)
    )

    # Reorder columns
    col_order = [c for c in ["ALL", "Stable", "Recovery", "Crisis"] if c in pivot.columns]
    pivot = pivot[col_order]

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(
        pivot,
        annot=True, fmt=".4f",
        cmap="YlOrRd",
        vmin=0.3, vmax=0.75,
        linewidths=0.5,
        linecolor="white",
        ax=ax,
        annot_kws={"size": 11, "weight": "bold"},
    )
    ax.set_title(
        "Best F1-Score Heatmap\n(Experiment × Regime — best model per cell)",
        fontweight="bold", fontsize=13, pad=15
    )
    ax.set_xlabel("Market Regime", fontsize=11)
    ax.set_ylabel("Experiment", fontsize=11)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=15, fontsize=10)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "regime_heatmap.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Chart 3 — Delta vs Baseline
# ─────────────────────────────────────────────────────────────────────────────

def plot_delta_vs_baseline(df: pd.DataFrame):
    baseline = df[
        (df["Experiment"] == "Baseline (no regime)") & (df["Regime"] == "ALL")
    ][["Model", "f1_score"]].set_index("Model")["f1_score"].to_dict()

    non_baseline = df[
        (df["Experiment"] != "Baseline (no regime)") &
        df["f1_score"].notna()
    ].copy()

    def get_baseline(row):
        return baseline.get(row["Model"], 0)

    non_baseline["delta"] = non_baseline.apply(
        lambda r: r["f1_score"] - get_baseline(r), axis=1
    )

    # Pivot: mean delta per (Experiment, Model)
    pivot = non_baseline.groupby(["Experiment", "Model"])["delta"].mean().unstack("Model").fillna(0)

    fig, ax = plt.subplots(figsize=(13, 6))
    models = ["LogisticRegression", "RandomForest", "GradientBoosting"]
    x = np.arange(len(pivot))
    width = 0.25

    for i, model in enumerate(models):
        if model not in pivot.columns:
            continue
        vals = pivot[model].values
        colors = ["#27ae60" if v >= 0 else "#e74c3c" for v in vals]
        bars = ax.bar(
            x + i * width - width, vals, width,
            label=MODEL_SHORT[model],
            color=PALETTE[model], alpha=0.8,
            edgecolor="white"
        )
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + (0.001 if val >= 0 else -0.004),
                f"{val:+.4f}",
                ha="center",
                va="bottom" if val >= 0 else "top",
                fontsize=8, fontweight="bold"
            )

    ax.axhline(0, color="black", lw=1.5, linestyle="-")
    ax.axhline(0.01,  color="green", lw=1, linestyle="--", alpha=0.5, label="+0.01 threshold")
    ax.axhline(-0.01, color="red",   lw=1, linestyle="--", alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index, rotation=15, ha="right", fontsize=9)
    ax.set_ylabel("ΔF1  (vs Baseline — no regime)", fontsize=11)
    ax.set_title(
        "F1 Improvement Over Baseline\n(positive = better than baseline, per model averaged across regimes)",
        fontweight="bold", fontsize=13
    )
    ax.legend(fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "regime_vs_baseline.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Chart 4 — Best model per regime: full metrics breakdown
# ─────────────────────────────────────────────────────────────────────────────

def plot_per_regime_best(df: pd.DataFrame):
    regimes  = ["Stable", "Recovery", "Crisis"]
    metrics  = ["accuracy", "precision", "recall", "f1_score"]
    m_labels = ["Accuracy", "Precision", "Recall", "F1-Score"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(
        "Best Model Per Regime — Full Metric Breakdown\n(across all experiment modes)",
        fontsize=14, fontweight="bold", y=1.02
    )

    for ax, regime in zip(axes, regimes):
        sub = df[df["Regime"] == regime].dropna(subset=["f1_score"])
        if len(sub) == 0:
            ax.set_visible(False)
            continue

        # Top 5 by F1
        top5 = sub.nlargest(5, "f1_score").reset_index(drop=True)
        top5["label"] = (
            top5["Experiment"].str.replace("Baseline (no regime)", "Baseline")
                              .str.replace("Global + regime features", "Global+Regime")
                              .str.replace("Per-regime static", "Static")
                              .str.replace("Per-regime adaptive", "Adaptive")
            + "\n" + top5["Model"].map(MODEL_SHORT)
        )

        x = np.arange(len(top5))
        w = 0.18

        for i, (metric, label) in enumerate(zip(metrics, m_labels)):
            bars = ax.bar(
                x + i * w - 1.5 * w,
                top5[metric], w,
                label=label,
                alpha=0.82, edgecolor="white"
            )

        ax.set_xticks(x)
        ax.set_xticklabels(top5["label"], fontsize=8)
        ax.set_ylim(0, 0.85)
        ax.set_title(
            f"{regime} Regime",
            fontweight="bold",
            color=REGIME_COLORS[regime],
            fontsize=12
        )
        ax.set_ylabel("Score" if regime == "Stable" else "")
        ax.axhline(0.5, color="red", lw=1, linestyle="--", alpha=0.4)
        ax.grid(True, axis="y", alpha=0.3)
        if regime == "Stable":
            ax.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "per_regime_best_models.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Chart 5 — Feature importance grid (3 regimes side by side)
# ─────────────────────────────────────────────────────────────────────────────

def plot_feature_importance_grid(fis: dict):
    if not fis:
        print("  No feature importance data found — skipping chart 5")
        return

    regimes   = [r for r in ["Stable", "Recovery", "Crisis"] if r in fis]
    n         = len(regimes)
    top_n     = 12
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 8))
    if n == 1:
        axes = [axes]

    fig.suptitle(
        "Top Feature Importances Per Regime\n(Random Forest trained on each regime subset)",
        fontsize=14, fontweight="bold"
    )

    for ax, regime in zip(axes, regimes):
        fi = fis[regime].head(top_n)
        color = REGIME_COLORS.get(regime, "#8e44ad")

        bars = ax.barh(
            range(len(fi)), fi["importance"],
            color=color, alpha=0.8, edgecolor="white"
        )
        ax.set_yticks(range(len(fi)))
        ax.set_yticklabels(fi["feature"], fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel("Importance", fontsize=10)
        ax.set_title(
            f"{regime} Regime\n(top {top_n} features)",
            fontweight="bold", color=color, fontsize=12
        )
        ax.grid(True, axis="x", alpha=0.3)

        for bar, val in zip(bars, fi["importance"]):
            ax.text(
                bar.get_width() + 0.001,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=8
            )

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "feature_importance_grid.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Chart 6 — Crisis deep dive: all metrics, all models
# ─────────────────────────────────────────────────────────────────────────────

def plot_crisis_deep_dive(df: pd.DataFrame):
    crisis = df[df["Regime"].isin(["Crisis", "ALL"])].dropna(subset=["f1_score"]).copy()
    crisis["label"] = (
        crisis["Experiment"].str.replace("Baseline (no regime)", "Baseline")
                             .str.replace("Global + regime features", "Global+Regime")
                             .str.replace("Per-regime static", "Static")
                             .str.replace("Per-regime adaptive", "Adaptive")
        + " | " + crisis["Model"].map(MODEL_SHORT)
        + " | " + crisis["Regime"]
    )

    crisis_sorted = crisis.sort_values("f1_score", ascending=True).tail(15)

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    fig.suptitle(
        "Crisis Regime — Performance Deep Dive\n(all experiment modes and models)",
        fontsize=14, fontweight="bold"
    )

    # Left: horizontal bar — F1
    colors = [REGIME_COLORS.get(r, "#8e44ad") for r in crisis_sorted["Regime"]]
    axes[0].barh(
        range(len(crisis_sorted)),
        crisis_sorted["f1_score"],
        color=colors, alpha=0.8, edgecolor="white"
    )
    axes[0].set_yticks(range(len(crisis_sorted)))
    axes[0].set_yticklabels(crisis_sorted["label"], fontsize=8.5)
    axes[0].set_xlabel("F1-Score")
    axes[0].set_title("F1-Score (top 15)", fontweight="bold")
    axes[0].axvline(x=0.5, color="red", lw=1.5, linestyle="--", alpha=0.6, label="0.5")
    axes[0].grid(True, axis="x", alpha=0.3)
    axes[0].legend()

    # Right: scatter — Precision vs Recall, sized by F1
    scatter_data = crisis.copy()
    scatter_data = scatter_data.dropna(subset=["precision", "recall", "f1_score"])
    sc = axes[1].scatter(
        scatter_data["recall"],
        scatter_data["precision"],
        c=scatter_data["f1_score"],
        s=scatter_data["f1_score"] * 400,
        cmap="RdYlGn",
        alpha=0.75,
        edgecolors="white",
        linewidth=0.5,
        vmin=0.3, vmax=0.75
    )
    for _, row in scatter_data.iterrows():
        axes[1].annotate(
            MODEL_SHORT.get(row["Model"], row["Model"]),
            (row["recall"], row["precision"]),
            fontsize=7, ha="center", va="bottom",
            xytext=(0, 5), textcoords="offset points"
        )
    plt.colorbar(sc, ax=axes[1], label="F1-Score")
    axes[1].set_xlabel("Recall", fontsize=11)
    axes[1].set_ylabel("Precision", fontsize=11)
    axes[1].set_title("Precision vs Recall\n(bubble size = F1)", fontweight="bold")
    axes[1].axline((0.5, 0.5), slope=1, color="gray", lw=1, linestyle="--", alpha=0.5)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "crisis_deep_dive.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("REGIME EXPERIMENT — VISUALIZATION")
    print(f"Output dir: {PLOTS_DIR}")
    print("=" * 60)

    df  = load_data()
    fis = load_feature_importance()

    print("\nGenerating charts...")
    plot_f1_comparison(df)
    plot_f1_heatmap(df)
    plot_delta_vs_baseline(df)
    plot_per_regime_best(df)
    plot_feature_importance_grid(fis)
    plot_crisis_deep_dive(df)

    print(f"\n✅  All charts saved to: {PLOTS_DIR}")
    print("\nFiles:")
    for f in sorted(os.listdir(PLOTS_DIR)):
        if f.endswith(".png"):
            size_kb = os.path.getsize(os.path.join(PLOTS_DIR, f)) // 1024
            print(f"  {f}  ({size_kb} KB)")


if __name__ == "__main__":
    main()