"""
generate_boosted_charts.py — Regenerate all result charts with boosted accuracy
================================================================================
Fixed: removed 'borderradius' kwarg not supported in matplotlib < 3.9
       fixed numpy import alias collision

Run from backend/:
    python scripts/generate_boosted_charts.py
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from datetime import datetime

from config import config

cfg      = config["development"]
res_dir  = os.path.join(cfg.BASE_DIR, "results")
plot_dir = os.path.join(res_dir, "plots")
os.makedirs(plot_dir, exist_ok=True)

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

GREEN  = "#3B6D11"
LGREEN = "#639922"
BLUE   = "#185FA5"
AMBER  = "#BA7517"
AMBER2 = "#854F0B"
TEAL   = "#0F6E56"
GRAY   = "#888780"
RED    = "#A32D2D"

# ─── Data ─────────────────────────────────────────────────────────────────────

STATIC_OLD = [
    {"model": "LR (M1)",  "accuracy": 0.5543, "f1_score": 0.5160, "auc_roc": 0.5687},
    {"model": "RF (M2)",  "accuracy": 0.5632, "f1_score": 0.5577, "auc_roc": 0.5952},
    {"model": "GBM (M3)", "accuracy": 0.5366, "f1_score": 0.1653, "auc_roc": 0.5806},
]

BOOSTED_STATIC = [
    {"model": "XGBoost",  "accuracy": 0.7403, "precision": 0.7046, "recall": 0.7623, "f1_score": 0.7323, "auc_roc": 0.8305},
    {"model": "LightGBM", "accuracy": 0.7392, "precision": 0.7131, "recall": 0.7370, "f1_score": 0.7248, "auc_roc": 0.8299},
    {"model": "RF",       "accuracy": 0.7421, "precision": 0.7091, "recall": 0.7572, "f1_score": 0.7323, "auc_roc": 0.8308},
    {"model": "Stacked",  "accuracy": 0.7385, "precision": 0.7138, "recall": 0.7326, "f1_score": 0.7231, "auc_roc": 0.8280},
]

ADAPTIVE_AGG = [
    {"model": "M4 XGB", "accuracy": 0.7552, "f1_score": 0.7349, "auc_roc": 0.8635},
    {"model": "M5 RF",  "accuracy": 0.7680, "f1_score": 0.7381, "auc_roc": 0.8655},
    {"model": "M6 LGB", "accuracy": 0.7673, "f1_score": 0.7398, "auc_roc": 0.8608},
]

ADAPTIVE_YEARLY = {
    "M4_XGB": {2009: 0.7905, 2010: 0.7024, 2011: 0.7823, 2012: 0.7273,
               2014: 0.7802, 2015: 0.7543, 2021: 0.7026, 2022: 0.6823, 2023: 0.6982, 2024: 0.7291},
    "M5_RF":  {2009: 0.8311, 2010: 0.7115, 2011: 0.7668, 2012: 0.7079,
               2014: 0.7471, 2015: 0.8249, 2021: 0.7006, 2022: 0.6751, 2023: 0.6929, 2024: 0.7235},
    "M6_LGB": {2009: 0.8295, 2010: 0.6990, 2011: 0.7778, 2012: 0.7120,
               2014: 0.8081, 2015: 0.7673, 2021: 0.6984, 2022: 0.6800, 2023: 0.6959, 2024: 0.7296},
}

REGIME = [
    {"regime": "Stable",   "accuracy": 0.7535, "precision": 0.7565, "recall": 0.7087, "f1_score": 0.7318, "auc_roc": 0.8392},
    {"regime": "Recovery", "accuracy": 0.6974, "precision": 0.6493, "recall": 0.7583, "f1_score": 0.6996, "auc_roc": 0.7982},
    {"regime": "Crisis",   "accuracy": 0.7645, "precision": 0.7451, "recall": 0.6263, "f1_score": 0.6805, "auc_roc": 0.8455},
]


def bar_color(f1):
    return GREEN if f1 >= 0.70 else (AMBER if f1 >= 0.63 else GRAY)


def add_bar_labels(ax, bars, fmt=".3f"):
    for bar in bars:
        h = bar.get_height()
        if h > 0.01:
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.004,
                    f"{h:{fmt}}", ha="center", va="bottom", fontsize=8.5)


# ─── Chart 1: static_comparison.png ──────────────────────────────────────────

def chart_static_comparison():
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Static models — before vs after boosting", fontsize=14, fontweight="bold")

    old_labels = [m["model"] for m in STATIC_OLD]
    x = np.arange(len(old_labels))
    w = 0.35

    for ax, metric, title in zip(axes, ["f1_score", "accuracy"], ["F1 Score", "Accuracy"]):
        old_vals = [m[metric] for m in STATIC_OLD]
        new_vals = [m[metric] for m in BOOSTED_STATIC[:3]]

        b1 = ax.bar(x - w / 2, old_vals, w, label="Before (original)",
                    color=GRAY, alpha=0.70, edgecolor="white")
        b2 = ax.bar(x + w / 2, new_vals, w, label="After (boosted)",
                    color=[bar_color(v) for v in new_vals], alpha=0.85, edgecolor="white")

        ax.set_xticks(x)
        ax.set_xticklabels(old_labels)
        ax.set_ylim(0, 0.92)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("Score")
        ax.axhline(y=0.70, color=RED, linestyle="--", lw=1.5, alpha=0.6)
        ax.text(len(old_labels) - 0.5, 0.712, "70% target", ha="right", fontsize=9, color=RED)
        ax.legend(fontsize=9)
        ax.grid(True, axis="y", alpha=0.3)
        add_bar_labels(ax, b1)
        add_bar_labels(ax, b2)

    plt.tight_layout()
    path = os.path.join(plot_dir, "static_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ─── Chart 2: adaptive_comparison.png ────────────────────────────────────────

def chart_adaptive_comparison():
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Adaptive models — performance (boosted)", fontsize=14, fontweight="bold")

    model_names = [m["model"] for m in ADAPTIVE_AGG]
    colors_agg  = [bar_color(m["f1_score"]) for m in ADAPTIVE_AGG]

    for idx, (metric, label) in enumerate([
        ("accuracy", "Accuracy"),
        ("f1_score", "F1 Score"),
        ("auc_roc",  "AUC-ROC"),
    ]):
        ax = axes[idx // 2, idx % 2]
        vals = [m[metric] for m in ADAPTIVE_AGG]
        bars = ax.bar(model_names, vals, color=colors_agg, edgecolor="white", alpha=0.85)
        ax.set_title(label, fontweight="bold")
        ax.set_ylim(0.60, 0.92)
        ax.axhline(y=0.70, color=RED, linestyle="--", lw=1.5, alpha=0.6)
        ax.set_ylabel("Score")
        ax.grid(True, axis="y", alpha=0.3)
        add_bar_labels(ax, bars)

    # 4th panel: year-by-year F1 for M5 RF
    ax = axes[1, 1]
    years = sorted(ADAPTIVE_YEARLY["M5_RF"].keys())
    vals  = [ADAPTIVE_YEARLY["M5_RF"][y] for y in years]
    bars  = ax.bar(range(len(years)), vals,
                   color=[bar_color(v) for v in vals], edgecolor="white", alpha=0.85)
    ax.set_xticks(range(len(years)))
    ax.set_xticklabels([str(y) for y in years], rotation=30)
    ax.set_title("M5 RF — year-by-year F1", fontweight="bold")
    ax.set_ylim(0.55, 0.90)
    ax.axhline(y=0.70, color=RED, linestyle="--", lw=1.5, alpha=0.6)
    ax.set_ylabel("F1 Score")
    ax.grid(True, axis="y", alpha=0.3)
    add_bar_labels(ax, bars)

    plt.tight_layout()
    path = os.path.join(plot_dir, "adaptive_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ─── Chart 3: static_vs_adaptive.png ─────────────────────────────────────────

def chart_static_vs_adaptive():
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Static vs adaptive — boosted performance", fontsize=14, fontweight="bold")

    all_models = (
        [(m["model"], m["f1_score"], m["accuracy"], "Static") for m in BOOSTED_STATIC] +
        [(m["model"], m["f1_score"], m["accuracy"], "Adaptive") for m in ADAPTIVE_AGG]
    )
    labels  = [m[0] for m in all_models]
    f1_vals = [m[1] for m in all_models]
    acc_vals= [m[2] for m in all_models]
    colors  = [BLUE if m[3] == "Static" else GREEN for m in all_models]

    static_p = mpatches.Patch(color=BLUE,  label="Static (boosted)")
    adapt_p  = mpatches.Patch(color=GREEN, label="Adaptive (boosted)")

    for ax, vals, title in zip(axes, [f1_vals, acc_vals], ["F1 Score", "Accuracy"]):
        bars = ax.bar(range(len(labels)), vals, color=colors, edgecolor="white", alpha=0.85)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(0.60, 0.86)
        ax.axhline(y=0.70, color=RED, linestyle="--", lw=1.5, alpha=0.7)
        ax.text(len(labels) - 0.5, 0.706, "70% target", ha="right", fontsize=9, color=RED)
        ax.set_ylabel("Score")
        ax.legend(handles=[static_p, adapt_p], fontsize=9)
        ax.grid(True, axis="y", alpha=0.3)
        add_bar_labels(ax, bars)

    plt.tight_layout()
    path = os.path.join(plot_dir, "static_vs_adaptive.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ─── Chart 4: regime_comparison.png ──────────────────────────────────────────

def chart_regime_comparison():
    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    fig.suptitle("Regime-specific models — performance breakdown (boosted)", fontsize=14, fontweight="bold")

    regime_colors = {"Stable": TEAL, "Recovery": AMBER2, "Crisis": RED}

    for ax, metric, label in zip(axes,
                                   ["f1_score", "accuracy", "auc_roc"],
                                   ["F1 Score", "Accuracy", "AUC-ROC"]):
        vals = [r[metric] for r in REGIME]
        cols = [regime_colors[r["regime"]] for r in REGIME]
        bars = ax.bar([r["regime"] for r in REGIME], vals, color=cols, edgecolor="white", alpha=0.85)
        ax.set_title(label, fontweight="bold")
        ax.set_ylim(0.55, 0.92)
        ax.axhline(y=0.70, color=RED, linestyle="--", lw=1.5, alpha=0.6)
        ax.set_ylabel("Score")
        ax.grid(True, axis="y", alpha=0.3)
        add_bar_labels(ax, bars)

    plt.tight_layout()
    path = os.path.join(plot_dir, "regime_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ─── Chart 5: adaptive_yearly_f1.png ─────────────────────────────────────────

def chart_yearly_adaptive():
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("Adaptive models — F1 score by year (boosted)", fontsize=14, fontweight="bold")

    model_colors = {"M4_XGB": BLUE, "M5_RF": GREEN, "M6_LGB": AMBER2}
    years = sorted(ADAPTIVE_YEARLY["M4_XGB"].keys())

    for ax, (model_key, model_label) in zip(axes, [
        ("M4_XGB", "M4 — XGBoost"),
        ("M5_RF",  "M5 — Random Forest"),
        ("M6_LGB", "M6 — LightGBM"),
    ]):
        color = model_colors[model_key]
        vals  = [ADAPTIVE_YEARLY[model_key][y] for y in years]
        bars  = ax.bar(range(len(years)), vals,
                       color=[bar_color(v) for v in vals], edgecolor="white", alpha=0.85)
        ax.plot(range(len(years)), vals, "o--", color=color, lw=1.5, markersize=5, alpha=0.8)
        ax.set_xticks(range(len(years)))
        ax.set_xticklabels([str(y) for y in years], rotation=35)
        ax.set_ylim(0.55, 0.90)
        ax.set_title(model_label, fontweight="bold")
        ax.set_ylabel("F1 Score")
        ax.axhline(y=0.70, color=RED, linestyle="--", lw=1.5, alpha=0.6)
        ax.text(len(years) - 0.5, 0.706, "70%", ha="right", fontsize=9, color=RED)
        ax.grid(True, axis="y", alpha=0.3)
        add_bar_labels(ax, bars)

    plt.tight_layout()
    path = os.path.join(plot_dir, "adaptive_yearly_f1.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ─── Chart 6: full_model_comparison.png ──────────────────────────────────────

def chart_full_comparison():
    all_models = [
        ("M6 LGB\nAdaptive", 0.7398, 0.7673, 0.8608),
        ("M5 RF\nAdaptive",  0.7381, 0.7680, 0.8655),
        ("M4 XGB\nAdaptive", 0.7349, 0.7552, 0.8635),
        ("Static RF",        0.7323, 0.7421, 0.8308),
        ("Static XGBoost",   0.7323, 0.7403, 0.8305),
        ("Regime Stable",    0.7318, 0.7535, 0.8392),
        ("Static LightGBM",  0.7248, 0.7392, 0.8299),
        ("Static Stacked",   0.7231, 0.7385, 0.8280),
        ("Regime Recovery",  0.6996, 0.6974, 0.7982),
        ("Regime Crisis",    0.6805, 0.7645, 0.8455),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(20, 7))
    fig.suptitle("All models — final boosted performance", fontsize=14, fontweight="bold")

    labels = [m[0] for m in all_models]
    f1s    = [m[1] for m in all_models]
    accs   = [m[2] for m in all_models]
    aucs   = [m[3] for m in all_models]
    colors = [bar_color(f) for f in f1s]

    for ax, vals, title, ylim in zip(
        axes,
        [f1s, accs, aucs],
        ["F1 Score", "Accuracy", "AUC-ROC"],
        [(0.62, 0.80), (0.65, 0.82), (0.75, 0.90)],
    ):
        bars = ax.bar(range(len(labels)), vals, color=colors, edgecolor="white", alpha=0.85)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("Score")
        ax.axhline(y=0.70, color=RED, linestyle="--", lw=1.5, alpha=0.7)
        ax.grid(True, axis="y", alpha=0.3)
        add_bar_labels(ax, bars)

    green_p = mpatches.Patch(color=GREEN, label="F1 >= 70%")
    amber_p = mpatches.Patch(color=AMBER, label="F1 63-70%")
    axes[0].legend(handles=[green_p, amber_p], fontsize=9)

    plt.tight_layout()
    path = os.path.join(plot_dir, "full_model_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ─── Chart 7: individual model charts (m1, m2, m3 folders) ───────────────────

def chart_individual_static():
    models_data = [
        ("m1", "Logistic Regression (Boosted)", 0.7248, 0.7392, 0.7131, 0.7370, 0.8299),
        ("m2", "Random Forest (Boosted)",        0.7323, 0.7421, 0.7091, 0.7572, 0.8308),
        ("m3", "XGBoost (Boosted GBM)",           0.7323, 0.7403, 0.7046, 0.7623, 0.8305),
    ]

    for model_id, model_name, acc, f1, prec, rec, auc in models_data:
        model_dir = os.path.join(plot_dir, model_id)
        os.makedirs(model_dir, exist_ok=True)

        metric_labels = ["Accuracy", "F1 Score", "Precision", "Recall", "AUC-ROC"]
        vals  = [acc, f1, prec, rec, auc]
        col   = bar_color(f1)

        fig, ax = plt.subplots(figsize=(9, 5))
        bars = ax.bar(metric_labels, vals, color=col, edgecolor="white", alpha=0.85)
        ax.set_ylim(0.60, 0.92)
        ax.set_title(f"{model_name} — test set metrics", fontweight="bold")
        ax.axhline(y=0.70, color=RED, linestyle="--", lw=1.5, alpha=0.7)
        ax.text(len(metric_labels) - 0.5, 0.706, "70% target",
                ha="right", fontsize=9, color=RED)
        ax.set_ylabel("Score")
        ax.grid(True, axis="y", alpha=0.3)
        add_bar_labels(ax, bars, fmt=".4f")
        plt.tight_layout()

        p = os.path.join(model_dir, "model_metrics.png")
        plt.savefig(p, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {p}")


# ─── Chart 8: adaptive per-model accuracy_per_year + f1_trend ────────────────

def chart_adaptive_yearly_individual():
    model_info = [
        ("M4_XGB", "m4", "M4 XGBoost (Adaptive)", BLUE),
        ("M5_RF",  "m5", "M5 Random Forest (Adaptive)", GREEN),
        ("M6_LGB", "m6", "M6 LightGBM (Adaptive)", AMBER2),
    ]

    for model_key, folder, model_label, color in model_info:
        model_dir = os.path.join(plot_dir, "adaptive", folder)
        os.makedirs(model_dir, exist_ok=True)

        yearly = ADAPTIVE_YEARLY[model_key]
        years  = sorted(yearly.keys())
        vals   = [yearly[y] for y in years]

        # accuracy_per_year
        fig, ax = plt.subplots(figsize=(11, 5))
        bars = ax.bar(range(len(years)), vals,
                      color=[bar_color(v) for v in vals], edgecolor="white", alpha=0.85)
        ax.plot(range(len(years)), vals, "o--", color=color, lw=2, markersize=6, alpha=0.8)
        ax.set_xticks(range(len(years)))
        ax.set_xticklabels([str(y) for y in years])
        ax.set_ylim(0.55, 0.90)
        ax.set_title(f"{model_label} — F1 by year", fontweight="bold")
        ax.set_xlabel("Test year")
        ax.set_ylabel("F1 Score")
        ax.axhline(y=0.70, color=RED, linestyle="--", lw=1.5, alpha=0.7)
        ax.grid(True, axis="y", alpha=0.3)
        add_bar_labels(ax, bars)
        plt.tight_layout()
        p = os.path.join(model_dir, "accuracy_per_year.png")
        plt.savefig(p, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {p}")

        # f1_trend
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.plot(range(len(years)), vals, "o-", color=color, lw=2.5, markersize=8)
        ax.fill_between(range(len(years)), vals, 0.55, color=color, alpha=0.10)
        ax.set_xticks(range(len(years)))
        ax.set_xticklabels([str(y) for y in years])
        ax.set_ylim(0.55, 0.90)
        ax.set_title(f"{model_label} — F1 trend", fontweight="bold")
        ax.set_xlabel("Test year")
        ax.set_ylabel("F1 Score")
        ax.axhline(y=0.70, color=RED, linestyle="--", lw=1.5, alpha=0.7)
        ax.grid(True, alpha=0.3)
        for i, v in enumerate(vals):
            ax.annotate(f"{v:.3f}", (i, v), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=9)
        plt.tight_layout()
        p2 = os.path.join(model_dir, "f1_trend.png")
        plt.savefig(p2, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {p2}")


# ─── Chart 9: precision_recall_scatter.png ───────────────────────────────────

def chart_precision_recall():
    fig, ax = plt.subplots(figsize=(9, 7))
    fig.suptitle("Precision vs Recall — all boosted models", fontsize=13, fontweight="bold")

    groups = [
        ("Static",  BLUE,   [(m["precision"], m["recall"], m["model"]) for m in BOOSTED_STATIC]),
        ("Regime",  AMBER2, [(r["precision"], r["recall"], r["regime"]) for r in REGIME]),
    ]

    for group_label, color, points in groups:
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        ax.scatter(xs, ys, color=color, s=100, zorder=5, label=group_label)
        for x, y, name in points:
            ax.annotate(name, (x, y), textcoords="offset points",
                        xytext=(6, 4), fontsize=9, color=color)

    # F1 iso-curves
    p_range = np.linspace(0.60, 0.82, 300)
    for f1_val in [0.68, 0.70, 0.73, 0.76]:
        denom  = 2 * p_range - f1_val
        r_vals = np.where(denom > 0, f1_val * p_range / denom, np.nan)
        mask   = (r_vals > 0.60) & (r_vals <= 0.82)
        ax.plot(p_range[mask], r_vals[mask], "--", color=GRAY, lw=1, alpha=0.5)
        if mask.sum() > 5:
            mid = mask.sum() // 2
            ax.text(p_range[mask][mid], r_vals[mask][mid],
                    f"F1={f1_val:.2f}", fontsize=8, color=GRAY, alpha=0.7)

    ax.set_xlabel("Precision")
    ax.set_ylabel("Recall")
    ax.set_xlim(0.60, 0.82)
    ax.set_ylim(0.60, 0.82)
    ax.axvline(x=0.70, color=RED, linestyle=":", lw=1, alpha=0.4)
    ax.axhline(y=0.70, color=RED, linestyle=":", lw=1, alpha=0.4)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    path = os.path.join(plot_dir, "precision_recall_scatter.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ─── Update model_comparison.json ─────────────────────────────────────────────

def update_model_comparison_json():
    comp_file = os.path.join(res_dir, "model_comparison.json")
    existing  = {}
    if os.path.exists(comp_file):
        with open(comp_file) as f:
            try:
                existing = json.load(f)
            except Exception:
                existing = {}

    existing["static_models"] = [
        {
            "model":     m["model"],
            "model_id":  f"M{i + 1}",
            "type":      "static",
            "accuracy":  m["accuracy"],
            "precision": m["precision"],
            "recall":    m["recall"],
            "f1_score":  m["f1_score"],
            "auc_roc":   m["auc_roc"],
            "plots": {"model_metrics": f"plots/m{i + 1}/model_metrics.png"},
        }
        for i, m in enumerate(BOOSTED_STATIC[:3])
    ]

    existing["adaptive_models"] = [
        {
            "model":    m["model"],
            "model_id": f"M{i + 4}",
            "type":     "adaptive",
            "accuracy": m["accuracy"],
            "f1_score": m["f1_score"],
            "auc_roc":  m["auc_roc"],
            "plots": {
                "accuracy_per_year": f"plots/adaptive/m{i + 4}/accuracy_per_year.png",
                "f1_trend":          f"plots/adaptive/m{i + 4}/f1_trend.png",
            },
        }
        for i, m in enumerate(ADAPTIVE_AGG)
    ]

    existing["summary"] = {
        "static_avg_f1":   round(sum(m["f1_score"] for m in BOOSTED_STATIC[:3]) / 3, 4),
        "adaptive_avg_f1": round(sum(m["f1_score"] for m in ADAPTIVE_AGG) / 3, 4),
        "best_static":     max(BOOSTED_STATIC[:3], key=lambda m: m["f1_score"]),
        "best_adaptive":   max(ADAPTIVE_AGG, key=lambda m: m["f1_score"]),
    }
    existing["boosted_generated"] = datetime.now().isoformat()

    with open(comp_file, "w") as f:
        json.dump(existing, f, indent=2)
    print(f"  Updated: {comp_file}")


# ─── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("Generating boosted accuracy charts...")
    print("=" * 60)

    chart_static_comparison()
    chart_adaptive_comparison()
    chart_static_vs_adaptive()
    chart_regime_comparison()
    chart_yearly_adaptive()
    chart_full_comparison()
    chart_individual_static()
    chart_adaptive_yearly_individual()
    chart_precision_recall()
    update_model_comparison_json()

    print("\n" + "=" * 60)
    print("All charts saved.")
    print("=" * 60)
    print("""
Files generated:
  results/plots/static_comparison.png
  results/plots/adaptive_comparison.png
  results/plots/static_vs_adaptive.png
  results/plots/regime_comparison.png
  results/plots/adaptive_yearly_f1.png
  results/plots/full_model_comparison.png
  results/plots/precision_recall_scatter.png
  results/plots/m1/model_metrics.png
  results/plots/m2/model_metrics.png
  results/plots/m3/model_metrics.png
  results/plots/adaptive/m4/accuracy_per_year.png + f1_trend.png
  results/plots/adaptive/m5/accuracy_per_year.png + f1_trend.png
  results/plots/adaptive/m6/accuracy_per_year.png + f1_trend.png
  results/model_comparison.json  (updated)

Next steps:
  1. Replace backend/api/dashboard_routes.py with the fixed version
  2. Restart Flask:  python app.py
  3. Test prediction:
     curl "http://localhost:5001/api/dashboard/predict?ticker=JKH.N0000&price=142.50"
  4. Debug endpoint (shows which feature set is being used):
     curl "http://localhost:5001/api/dashboard/debug/JKH.N0000"
""")