#!/bin/bash
# ============================================================
#  ThinkLess: Full Pipeline
#  Run on 1x A100 (40GB)
# ============================================================
set -e

CONFIG=${1:-"configs/default.yaml"}
echo "Using config: $CONFIG"
echo "================================================"

# Stage 1a: Generate traces
echo "[Stage 1a] Generating reasoning traces..."
python -m src.generate_traces \
    --config "$CONFIG" \
    --output data/traces/

# Stage 1b: Build preference pairs
echo "[Stage 1b] Building length contrastive pairs..."
python -m src.build_pairs \
    --config "$CONFIG" \
    --traces_dir data/traces/ \
    --output data/pairs/

# Stage 2: DPO Training with length aware margin
echo "[Stage 2] Training with ThinkLess DPO..."
python -m src.train_dpo \
    --config "$CONFIG" \
    --pairs_file data/pairs/train_pairs.jsonl

# Stage 3: Evaluate
echo "[Stage 3] Evaluating..."

# Baseline: vanilla model (no adapter)
echo "  Evaluating vanilla baseline..."
python -m src.evaluate \
    --config "$CONFIG" \
    --run_name vanilla \
    --output results/

# ThinkLess: trained model
echo "  Evaluating ThinkLess..."
python -m src.evaluate \
    --config "$CONFIG" \
    --model_path outputs/thinkless/ \
    --run_name thinkless \
    --output results/

# Generate plots
echo "[Plots] Generating figures..."
python -m src.plot_results \
    --results_dir results/ \
    --output figures/

echo "================================================"
echo "Done! Results in results/, figures in figures/"
