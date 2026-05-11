"""
Generate all figures for the ThinkLess project report.

Usage:
    cd /path/to/thinkless
    python scripts/generate_all_plots.py

Outputs 8 figures to figures/ directory (both PDF and PNG).
"""

import json
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# Add project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ---- Style ----
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "savefig.dpi": 300,
})

TL_COLOR = "#2563EB"
VAN_COLOR = "#94A3B8"
TL4K_COLOR = "#7C3AED"
VAN4K_COLOR = "#64748B"
ACCENT = "#EF4444"

RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def save(fig, name):
    fig.savefig(FIGURES_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIGURES_DIR / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {name}.pdf / .png")


# ---- Load all data ----
print("Loading data...")
tl_met = load_json(RESULTS_DIR / "thinkless_metrics.json")
van_met = load_json(RESULTS_DIR / "vanilla_metrics.json")
tl4k_met = load_json(RESULTS_DIR / "thinkless_4k_metrics.json")
van4k_met = load_json(RESULTS_DIR / "vanilla_4k_metrics.json")

tl_gsm = load_jsonl(RESULTS_DIR / "thinkless_gsm8k_results.jsonl")
van_gsm = load_jsonl(RESULTS_DIR / "vanilla_gsm8k_results.jsonl")
tl_math = load_jsonl(RESULTS_DIR / "thinkless_math_results.jsonl")
van_math = load_jsonl(RESULTS_DIR / "vanilla_math_results.jsonl")

tl4k_gsm = load_jsonl(RESULTS_DIR / "thinkless_4k_gsm8k_results.jsonl")
van4k_gsm = load_jsonl(RESULTS_DIR / "vanilla_4k_gsm8k_results.jsonl")
tl4k_math = load_jsonl(RESULTS_DIR / "thinkless_4k_math_results.jsonl")
van4k_math = load_jsonl(RESULTS_DIR / "vanilla_4k_math_results.jsonl")

training_log = load_json(RESULTS_DIR / "training_log.json")

print(f"  Loaded {len(training_log)} training log entries")

# ============================================================
# FIGURE 1: Pareto frontier (all 4 configs, both datasets)
# ============================================================
print("\nFigure 1: Pareto frontier...")
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

configs = [
    ("Vanilla @2k", van_met, VAN_COLOR, "o", 140),
    ("ThinkLess @2k", tl_met, TL_COLOR, "*", 260),
    ("Vanilla @4k", van4k_met, VAN4K_COLOR, "s", 140),
    ("ThinkLess @4k", tl4k_met, TL4K_COLOR, "P", 200),
]

for ax, ds in zip(axes, ["gsm8k", "math"]):
    for label, met, color, marker, size in configs:
        m = met[ds]["metrics"]
        ax.scatter(m["avg_tokens"], m["accuracy"] * 100, c=color, marker=marker,
                   s=size, label=label, edgecolors="white", linewidths=1.5, zorder=5)

    # Arrow from vanilla@2k to thinkless@2k
    v = van_met[ds]["metrics"]
    t = tl_met[ds]["metrics"]
    ax.annotate("", xy=(t["avg_tokens"], t["accuracy"] * 100),
                xytext=(v["avg_tokens"], v["accuracy"] * 100),
                arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.8, ls="--"))

    delta_acc = (t["accuracy"] - v["accuracy"]) * 100
    delta_tok = (1 - t["avg_tokens"] / v["avg_tokens"]) * 100
    ax.text(0.05, 0.95,
            f"+{delta_acc:.1f}pp acc\n{delta_tok:.0f}% tokens",
            transform=ax.transAxes, fontsize=10, va="top", fontweight="bold",
            color=ACCENT,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor=ACCENT, alpha=0.8))

    ax.set_xlabel("Average Reasoning Tokens", fontweight="bold")
    ax.set_ylabel("Accuracy (%)", fontweight="bold")
    ax.set_title(ds.upper(), fontweight="bold")
    ax.legend(loc="upper right", framealpha=0.9, edgecolor="#E2E8F0")
    ax.grid(True, alpha=0.3, linestyle=":")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

fig.suptitle("Accuracy vs. Token Efficiency", fontweight="bold", fontsize=14, y=1.02)
plt.tight_layout()
save(fig, "fig1_pareto")


# ============================================================
# FIGURE 2: Token distributions (@2k and @4k)
# ============================================================
print("Figure 2: Token distributions...")
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

plot_configs = [
    (axes[0, 0], "GSM8K @2048", van_gsm, tl_gsm, 2100),
    (axes[0, 1], "MATH @2048", van_math, tl_math, 2100),
    (axes[1, 0], "GSM8K @4096", van4k_gsm, tl4k_gsm, 4200),
    (axes[1, 1], "MATH @4096", van4k_math, tl4k_math, 4200),
]

for ax, title, van_res, tl_res, xmax in plot_configs:
    van_tok = [r["num_tokens"] for r in van_res]
    tl_tok = [r["num_tokens"] for r in tl_res]
    bins = np.linspace(0, xmax, 50)

    ax.hist(van_tok, bins=bins, alpha=0.55, color=VAN_COLOR,
            label=f"Vanilla ($\\mu$={np.mean(van_tok):.0f})", edgecolor="white")
    ax.hist(tl_tok, bins=bins, alpha=0.7, color=TL_COLOR,
            label=f"ThinkLess ($\\mu$={np.mean(tl_tok):.0f})", edgecolor="white")
    ax.axvline(np.mean(van_tok), color=VAN_COLOR, ls="--", alpha=0.8, lw=1.5)
    ax.axvline(np.mean(tl_tok), color=TL_COLOR, ls="--", alpha=0.8, lw=1.5)

    ax.set_xlabel("Tokens")
    ax.set_ylabel("Count")
    ax.set_title(title, fontweight="bold")
    ax.legend(fontsize=8, framealpha=0.9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

plt.tight_layout()
save(fig, "fig2_token_distributions")


# ============================================================
# FIGURE 3: Training curves
# ============================================================
print("Figure 3: Training curves...")
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

epochs = [s["epoch"] for s in training_log]
losses = [s["loss"] for s in training_log]
margins = [s["rewards/margins"] for s in training_log]
rew_acc = [s["rewards/accuracies"] for s in training_log]
lr = [s["learning_rate"] for s in training_log]

axes[0].plot(epochs, losses, color=TL_COLOR, lw=1.2, alpha=0.7)
# Smoothed
window = 20
if len(losses) > window:
    smooth_loss = np.convolve(losses, np.ones(window)/window, mode="valid")
    smooth_ep = epochs[window-1:]
    axes[0].plot(smooth_ep, smooth_loss, color=TL_COLOR, lw=2.5)
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("DPO Loss")
axes[0].set_title("Training Loss", fontweight="bold")

axes[1].plot(epochs, margins, color="#EF4444", lw=1.2, alpha=0.7)
if len(margins) > window:
    smooth_m = np.convolve(margins, np.ones(window)/window, mode="valid")
    axes[1].plot(smooth_ep, smooth_m, color="#EF4444", lw=2.5)
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Reward Margin")
axes[1].set_title("Reward Margins", fontweight="bold")

axes[2].plot(epochs, rew_acc, color="#10B981", lw=1.2, alpha=0.7)
if len(rew_acc) > window:
    smooth_a = np.convolve(rew_acc, np.ones(window)/window, mode="valid")
    axes[2].plot(smooth_ep, smooth_a, color="#10B981", lw=2.5)
axes[2].set_xlabel("Epoch")
axes[2].set_ylabel("Preference Accuracy")
axes[2].set_title("Rewards / Accuracies", fontweight="bold")

for ax in axes:
    ax.grid(True, alpha=0.3, linestyle=":")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

plt.tight_layout()
save(fig, "fig3_training_curves")


# ============================================================
# FIGURE 4: Difficulty stratified accuracy
# ============================================================
print("Figure 4: Difficulty analysis...")
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
w = 0.35

# GSM8K
tl_s = tl_met["gsm8k"]["difficulty_analysis"]
van_s = van_met["gsm8k"]["difficulty_analysis"]
levels = [l for l in ["easy", "medium", "hard"] if l in tl_s and l in van_s]
x = np.arange(len(levels))
axes[0].bar(x - w/2, [van_s[l]["accuracy"]*100 for l in levels], w,
            label="Vanilla", color=VAN_COLOR)
axes[0].bar(x + w/2, [tl_s[l]["accuracy"]*100 for l in levels], w,
            label="ThinkLess", color=TL_COLOR)
axes[0].set_xticks(x)
axes[0].set_xticklabels([l.capitalize() for l in levels])
axes[0].set_ylabel("Accuracy (%)", fontweight="bold")
axes[0].set_title("GSM8K", fontweight="bold")
axes[0].legend(fontsize=9)

# MATH by level
math_lev_tl = defaultdict(lambda: {"c": 0, "t": 0})
math_lev_van = defaultdict(lambda: {"c": 0, "t": 0})
for r in tl_math:
    lev = r.get("level", "unknown")
    math_lev_tl[lev]["t"] += 1
    if r["is_correct"]: math_lev_tl[lev]["c"] += 1
for r in van_math:
    lev = r.get("level", "unknown")
    math_lev_van[lev]["t"] += 1
    if r["is_correct"]: math_lev_van[lev]["c"] += 1

m_levels = ["Level 1", "Level 2", "Level 3", "Level 4", "Level 5"]
x_m = np.arange(len(m_levels))
van_a = [math_lev_van[l]["c"]/max(math_lev_van[l]["t"],1)*100 for l in m_levels]
tl_a = [math_lev_tl[l]["c"]/max(math_lev_tl[l]["t"],1)*100 for l in m_levels]
axes[1].bar(x_m - w/2, van_a, w, label="Vanilla", color=VAN_COLOR)
axes[1].bar(x_m + w/2, tl_a, w, label="ThinkLess", color=TL_COLOR)
axes[1].set_xticks(x_m)
axes[1].set_xticklabels([f"L{i+1}" for i in range(5)])
axes[1].set_ylabel("Accuracy (%)", fontweight="bold")
axes[1].set_title("MATH", fontweight="bold")
axes[1].legend(fontsize=9)

for ax in axes:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3, linestyle=":")

plt.tight_layout()
save(fig, "fig4_difficulty")


# ============================================================
# FIGURE 5: MATH by subject (accuracy + tokens)
# ============================================================
print("Figure 5: MATH by subject...")
subjects = ["algebra", "counting_and_probability", "geometry",
            "intermediate_algebra", "number_theory", "prealgebra", "precalculus"]
subject_labels = ["Algebra", "Count/Prob", "Geometry", "Int. Algebra",
                  "Num Theory", "Pre-Algebra", "Pre-Calc"]

subj_tl = defaultdict(lambda: {"c": 0, "t": 0, "tok": []})
subj_van = defaultdict(lambda: {"c": 0, "t": 0, "tok": []})
for r in tl_math:
    s = r.get("type", "unknown")
    subj_tl[s]["t"] += 1; subj_tl[s]["tok"].append(r["num_tokens"])
    if r["is_correct"]: subj_tl[s]["c"] += 1
for r in van_math:
    s = r.get("type", "unknown")
    subj_van[s]["t"] += 1; subj_van[s]["tok"].append(r["num_tokens"])
    if r["is_correct"]: subj_van[s]["c"] += 1

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
x_s = np.arange(len(subjects))

va = [subj_van[s]["c"]/max(subj_van[s]["t"],1)*100 for s in subjects]
ta = [subj_tl[s]["c"]/max(subj_tl[s]["t"],1)*100 for s in subjects]
ax1.bar(x_s - w/2, va, w, label="Vanilla", color=VAN_COLOR)
ax1.bar(x_s + w/2, ta, w, label="ThinkLess", color=TL_COLOR)
ax1.set_xticks(x_s)
ax1.set_xticklabels(subject_labels, rotation=15, ha="right")
ax1.set_ylabel("Accuracy (%)", fontweight="bold")
ax1.set_title("Accuracy by Subject", fontweight="bold")
ax1.legend(fontsize=9)

vt = [np.mean(subj_van[s]["tok"]) if subj_van[s]["tok"] else 0 for s in subjects]
tt = [np.mean(subj_tl[s]["tok"]) if subj_tl[s]["tok"] else 0 for s in subjects]
ax2.bar(x_s - w/2, vt, w, label="Vanilla", color=VAN_COLOR)
ax2.bar(x_s + w/2, tt, w, label="ThinkLess", color=TL_COLOR)
ax2.set_xticks(x_s)
ax2.set_xticklabels(subject_labels, rotation=15, ha="right")
ax2.set_ylabel("Avg Tokens", fontweight="bold")
ax2.set_title("Token Usage by Subject", fontweight="bold")
ax2.legend(fontsize=9)

for ax in [ax1, ax2]:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3, linestyle=":")

plt.tight_layout()
save(fig, "fig5_math_subjects")


# ============================================================
# FIGURE 6: Token ceiling analysis
# ============================================================
print("Figure 6: Token ceiling analysis...")
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, ds in zip(axes, ["gsm8k", "math"]):
    methods = ["Vanilla", "ThinkLess"]
    tok_2k = [van_met[ds]["metrics"]["avg_tokens"], tl_met[ds]["metrics"]["avg_tokens"]]
    tok_4k = [van4k_met[ds]["metrics"]["avg_tokens"], tl4k_met[ds]["metrics"]["avg_tokens"]]
    acc_2k = [van_met[ds]["metrics"]["accuracy"]*100, tl_met[ds]["metrics"]["accuracy"]*100]
    acc_4k = [van4k_met[ds]["metrics"]["accuracy"]*100, tl4k_met[ds]["metrics"]["accuracy"]*100]

    x = np.arange(len(methods))
    w2 = 0.35

    bars1 = ax.bar(x - w2/2, tok_2k, w2, label="@2048 tokens", color=VAN_COLOR, alpha=0.8)
    bars2 = ax.bar(x + w2/2, tok_4k, w2, label="@4096 tokens", color=TL_COLOR, alpha=0.8)

    # Add accuracy labels on top of bars
    for i, (b1, b2) in enumerate(zip(bars1, bars2)):
        ax.text(b1.get_x() + b1.get_width()/2, b1.get_height() + 40,
                f"{acc_2k[i]:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.text(b2.get_x() + b2.get_width()/2, b2.get_height() + 40,
                f"{acc_4k[i]:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylabel("Avg Tokens", fontweight="bold")
    ax.set_title(ds.upper(), fontweight="bold")
    ax.legend(fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3, linestyle=":")

fig.suptitle("Token Ceiling Analysis: What Happens with More Room?",
             fontweight="bold", fontsize=13, y=1.02)
plt.tight_layout()
save(fig, "fig6_token_ceiling")


# ============================================================
# FIGURE 7: Pair construction statistics
# ============================================================
print("Figure 7: Pair statistics...")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

for ax, ds in zip(axes, ["gsm8k", "math"]):
    pairs = load_jsonl(f"data/pairs/{ds}_pairs.jsonl")
    eff = [p for p in pairs if p["pair_type"] == "efficiency"]

    if eff:
        ratios = [p["length_ratio"] for p in eff]
        ax.hist(ratios, bins=40, color=TL_COLOR, alpha=0.75, edgecolor="white")
        ax.axvline(np.mean(ratios), color=ACCENT, ls="--", lw=2,
                   label=f"Mean: {np.mean(ratios):.2f}x")
        ax.axvline(np.median(ratios), color="#10B981", ls="--", lw=2,
                   label=f"Median: {np.median(ratios):.2f}x")

    ax.set_xlabel("Length Ratio (rejected / chosen)")
    ax.set_ylabel("Count")
    ax.set_title(f"{ds.upper()} Efficiency Pairs (n={len(eff)})", fontweight="bold")
    ax.legend(fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

plt.tight_layout()
save(fig, "fig7_pair_statistics")


# ============================================================
# FIGURE 8: Trace pass rate distribution
# ============================================================
print("Figure 8: Trace pass rates...")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

for ax, ds in zip(axes, ["gsm8k", "math"]):
    traces = load_jsonl(f"data/traces/{ds}_traces.jsonl")
    pass_rates = [t["pass_rate"] for t in traces]

    ax.hist(pass_rates, bins=np.linspace(0, 1, 21), color=TL_COLOR, alpha=0.75,
            edgecolor="white")
    ax.axvline(np.mean(pass_rates), color=ACCENT, ls="--", lw=2,
               label=f"Mean: {np.mean(pass_rates):.1%}")

    n_problems = len(traces)
    n_with_correct = sum(1 for t in traces if t["num_correct"] > 0)
    ax.text(0.95, 0.95,
            f"n={n_problems}\n"
            f"w/ correct: {n_with_correct/n_problems:.1%}",
            transform=ax.transAxes, fontsize=9, va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                      edgecolor="#CBD5E1", alpha=0.9))

    ax.set_xlabel("Pass Rate (correct / K)")
    ax.set_ylabel("Count")
    ax.set_title(f"{ds.upper()} (K=16 traces per problem)", fontweight="bold")
    ax.legend(fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

plt.tight_layout()
save(fig, "fig8_trace_pass_rates")


# ============================================================
# Done
# ============================================================
print(f"\nAll figures saved to {FIGURES_DIR}/")
print("Figures generated:")
for f in sorted(FIGURES_DIR.glob("fig*.pdf")):
    print(f"  {f.name}")
