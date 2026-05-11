#!/bin/bash
# ============================================================
#  ThinkLess: Quick Debug Run (5 problems, 4 traces each)
#  Use this to verify the pipeline works before full run.
# ============================================================
set -e

echo "============================================"
echo " ThinkLess Debug Run (small subset)"
echo "============================================"

# Stage 1a: Generate traces (5 problems, 4 traces each)
echo "[1a] Generating traces (5 problems)..."
python -m src.generate_traces \
    --config configs/default.yaml \
    --output data/debug_traces/ \
    --dataset gsm8k \
    --max_problems 5

# Stage 1b: Build pairs
echo "[1b] Building pairs..."
python -m src.build_pairs \
    --config configs/default.yaml \
    --traces_dir data/debug_traces/ \
    --output data/debug_pairs/

# Check pair count
PAIR_COUNT=$(wc -l < data/debug_pairs/train_pairs.jsonl 2>/dev/null || echo "0")
echo "  Generated ${PAIR_COUNT} pairs"

if [ "$PAIR_COUNT" -eq "0" ]; then
    echo "  WARNING: No pairs generated. This can happen if the model"
    echo "  doesn't produce enough correct traces. Try increasing"
    echo "  --max_problems or adjusting temperature."
    exit 1
fi

# Stage 2: Quick DPO training (1 epoch)
echo "[2] Training (1 epoch, debug)..."
python -m src.train_dpo \
    --config configs/default.yaml \
    --pairs_file data/debug_pairs/train_pairs.jsonl \
    --output_dir outputs/debug/

# Stage 3: Quick eval (10 problems)
echo "[3] Evaluating (10 problems)..."
python -m src.evaluate \
    --config configs/default.yaml \
    --model_path outputs/debug/ \
    --run_name debug \
    --output results/debug/ \
    --dataset gsm8k \
    --max_problems 10

echo ""
echo "============================================"
echo " Debug run complete!"
echo " If this ran without errors, the full"
echo " pipeline is ready."
echo "============================================"
