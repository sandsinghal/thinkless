"""
Visualization: Generate plots for the ThinkLess paper.

Usage:
    python -m src.plot_results --results_dir results/ --output figures/

Generates:
  1. Pareto frontier (accuracy vs avg tokens) across methods
  2. Token distribution histograms
  3. Difficulty stratified bar charts
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns

from src.utils import load_jsonl

matplotlib.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 150,
})

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Colour palette for methods
METHOD_COLORS = {
    "Vanilla CoT": "#94A3B8",
    "GRPO-LEAD": "#EF4444",
    "DiffAdapt": "#F59E0B",
    "NOWAIT": "#8B5CF6",
    "DPO-VP": "#06B6D4",
    "ThinkLess (no margin)": "#10B981",
    "ThinkLess": "#2563EB",
}

METHOD_MARKERS = {
    "Vanilla CoT": "o",
    "GRPO-LEAD": "s",
    "DiffAdapt": "D",
    "NOWAIT": "^",
    "DPO-VP": "v",
    "ThinkLess (no margin)": "p",
    "ThinkLess": "*",
}


def plot_pareto_frontier(
    method_metrics: Dict[str, Dict],
    dataset_name: str,
    output_path: str,
):
    """
    Plot accuracy vs average tokens Pareto frontier.
    This is the central figure of the paper.
    """
    fig, ax = plt.subplots(figsize=(8, 5.5))

    for method_name, metrics in method_metrics.items():
        color = METHOD_COLORS.get(method_name, "#64748B")
        marker = METHOD_MARKERS.get(method_name, "o")
        size = 200 if method_name == "ThinkLess" else 120

        ax.scatter(
            metrics["avg_tokens"],
            metrics["accuracy"] * 100,
            c=color,
            marker=marker,
            s=size,
            label=method_name,
            edgecolors="white",
            linewidths=1.5,
            zorder=5,
        )

    ax.set_xlabel("Average Reasoning Tokens", fontweight="bold")
    ax.set_ylabel("Accuracy (%)", fontweight="bold")
    ax.set_title(f"Accuracy vs. Token Efficiency ({dataset_name.upper()})", fontweight="bold")
    ax.legend(loc="upper right", framealpha=0.9, edgecolor="#E2E8F0")
    ax.grid(True, alpha=0.3, linestyle=":")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close()
    logger.info(f"Saved Pareto frontier plot to {output_path}")


def plot_token_distribution(
    method_results: Dict[str, List[Dict]],
    dataset_name: str,
    output_path: str,
):
    """Plot token count distribution histograms for each method."""
    methods = list(method_results.keys())
    n_methods = len(methods)
    fig, axes = plt.subplots(1, n_methods, figsize=(4 * n_methods, 4), sharey=True)

    if n_methods == 1:
        axes = [axes]

    for ax, method_name in zip(axes, methods):
        tokens = [r["num_tokens"] for r in method_results[method_name]]
        color = METHOD_COLORS.get(method_name, "#64748B")

        ax.hist(tokens, bins=40, color=color, alpha=0.75, edgecolor="white")
        ax.set_title(method_name, fontweight="bold", fontsize=10)
        ax.set_xlabel("Tokens")
        ax.axvline(np.mean(tokens), color="black", linestyle=":", alpha=0.7,
                    label=f"Mean: {np.mean(tokens):.0f}")
        ax.legend(fontsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Count")
    fig.suptitle(
        f"Token Distribution by Method ({dataset_name.upper()})",
        fontweight="bold", y=1.02,
    )

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close()
    logger.info(f"Saved token distribution plot to {output_path}")


def plot_difficulty_analysis(
    method_strata: Dict[str, Dict[str, Dict]],
    dataset_name: str,
    output_path: str,
):
    """Plot difficulty stratified accuracy and token usage."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    levels = ["easy", "medium", "hard"]
    x = np.arange(len(levels))
    width = 0.8 / max(len(method_strata), 1)

    for i, (method_name, strata) in enumerate(method_strata.items()):
        color = METHOD_COLORS.get(method_name, "#64748B")
        accs = [strata.get(lev, {}).get("accuracy", 0) * 100 for lev in levels]
        toks = [strata.get(lev, {}).get("avg_tokens", 0) for lev in levels]

        offset = (i - len(method_strata) / 2 + 0.5) * width
        ax1.bar(x + offset, accs, width, label=method_name, color=color, alpha=0.85)
        ax2.bar(x + offset, toks, width, label=method_name, color=color, alpha=0.85)

    for ax, ylabel, title in [
        (ax1, "Accuracy (%)", "Accuracy by Difficulty"),
        (ax2, "Avg Tokens", "Token Usage by Difficulty"),
    ]:
        ax.set_xticks(x)
        ax.set_xticklabels([l.capitalize() for l in levels])
        ax.set_ylabel(ylabel, fontweight="bold")
        ax.set_title(title, fontweight="bold")
        ax.legend(fontsize=8, framealpha=0.9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.3, linestyle=":")

    fig.suptitle(
        f"Difficulty Stratified Analysis ({dataset_name.upper()})",
        fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close()
    logger.info(f"Saved difficulty analysis plot to {output_path}")


def plot_ablation_margin(
    ablation_data: Dict[str, Dict],
    dataset_name: str,
    output_path: str,
):
    """Plot ablation over margin alpha values."""
    alphas = sorted(ablation_data.keys(), key=float)
    accs = [ablation_data[a]["accuracy"] * 100 for a in alphas]
    toks = [ablation_data[a]["avg_tokens"] for a in alphas]
    alphas_float = [float(a) for a in alphas]

    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax2 = ax1.twinx()

    line1 = ax1.plot(alphas_float, accs, "o-", color="#2563EB", linewidth=2,
                     markersize=8, label="Accuracy", zorder=5)
    line2 = ax2.plot(alphas_float, toks, "s--", color="#EF4444", linewidth=2,
                     markersize=8, label="Avg Tokens", zorder=5)

    ax1.set_xlabel(r"Margin $\alpha$", fontweight="bold")
    ax1.set_ylabel("Accuracy (%)", color="#2563EB", fontweight="bold")
    ax2.set_ylabel("Avg Tokens", color="#EF4444", fontweight="bold")
    ax1.set_title(f"Margin Ablation ({dataset_name.upper()})", fontweight="bold")

    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="center right", framealpha=0.9)

    ax1.grid(True, alpha=0.3, linestyle=":")
    ax1.spines["top"].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close()
    logger.info(f"Saved margin ablation plot to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate ThinkLess plots")
    parser.add_argument("--results_dir", type=str, default="results/")
    parser.add_argument("--output", type=str, default="figures/")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load all metrics files
    metrics_files = list(results_dir.glob("*_metrics.json"))

    if not metrics_files:
        logger.warning(f"No metrics files found in {results_dir}")
        logger.info("Run evaluation first, then use this script to generate plots.")
        logger.info("Example: python -m src.evaluate --run_name vanilla --model_path None")
        return

    # Aggregate metrics by method and dataset
    all_data = {}
    for mf in metrics_files:
        run_name = mf.stem.replace("_metrics", "")
        with open(mf) as f:
            all_data[run_name] = json.load(f)

    # Generate plots for each dataset
    for dataset_name in ["gsm8k", "math"]:
        method_metrics = {}
        for run_name, data in all_data.items():
            if dataset_name in data:
                method_metrics[run_name] = data[dataset_name]["metrics"]

        if method_metrics:
            plot_pareto_frontier(
                method_metrics,
                dataset_name,
                str(output_dir / f"pareto_{dataset_name}.pdf"),
            )

    logger.info(f"\nAll plots saved to {output_dir}")


if __name__ == "__main__":
    main()
