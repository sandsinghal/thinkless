#!/bin/bash
# ============================================================
#  ThinkLess: Ablation Experiments
#  Run on 1x A100 (40GB)
# ============================================================
set -e

CONFIG="configs/default.yaml"
PAIRS_FILE="data/pairs/train_pairs.jsonl"

echo "============================================"
echo " ThinkLess Ablation Suite"
echo "============================================"

# Ablation 1: Margin alpha values
echo ""
echo "[Ablation 1] Margin alpha sweep..."
for ALPHA in 0.0 0.5 1.0 2.0 5.0; do
    echo "  Training with alpha=${ALPHA}..."
    python -m src.train_dpo \
        --config "$CONFIG" \
        --pairs_file "$PAIRS_FILE" \
        --alpha "$ALPHA" \
        --margin_type linear \
        --output_dir "outputs/ablation_alpha_${ALPHA}"

    echo "  Evaluating alpha=${ALPHA}..."
    python -m src.evaluate \
        --config "$CONFIG" \
        --model_path "outputs/ablation_alpha_${ALPHA}" \
        --run_name "alpha_${ALPHA}" \
        --output results/ablations/
done

# Ablation 2: Margin type
echo ""
echo "[Ablation 2] Margin type comparison..."
for MARGIN in none linear log; do
    echo "  Training with margin_type=${MARGIN}..."
    python -m src.train_dpo \
        --config "$CONFIG" \
        --pairs_file "$PAIRS_FILE" \
        --alpha 1.0 \
        --margin_type "$MARGIN" \
        --output_dir "outputs/ablation_margin_${MARGIN}"

    echo "  Evaluating margin_type=${MARGIN}..."
    python -m src.evaluate \
        --config "$CONFIG" \
        --model_path "outputs/ablation_margin_${MARGIN}" \
        --run_name "margin_${MARGIN}" \
        --output results/ablations/
done

echo ""
echo "============================================"
echo " Ablations complete!"
echo " Results in results/ablations/"
echo "============================================"
