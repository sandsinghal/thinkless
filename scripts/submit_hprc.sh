#!/bin/bash
# ============================================================
#  ThinkLess: HPRC Grace Cluster (TAMU) SLURM Job Script
#  Requests 1x A100 GPU node on the Grace gpu partition
#
#  Usage (run one stage at a time):
#    sbatch scripts/submit_hprc.sh debug          # ~10 min   verify setup
#    sbatch scripts/submit_hprc.sh generate       # ~1-2 hrs  sample traces
#    sbatch scripts/submit_hprc.sh pairs          # ~5 min    build pairs
#    sbatch scripts/submit_hprc.sh train          # ~2-3 hrs  DPO training
#    sbatch scripts/submit_hprc.sh eval           # ~30 min   eval ThinkLess
#    sbatch scripts/submit_hprc.sh eval_baseline  # ~30 min   eval vanilla
#    sbatch scripts/submit_hprc.sh eval_4k        # ~60 min   eval ThinkLess @4096 tokens
#    sbatch scripts/submit_hprc.sh eval_baseline_4k # ~60 min eval vanilla @4096 tokens
#    sbatch scripts/submit_hprc.sh plot           # ~1 min    make figures
#    sbatch scripts/submit_hprc.sh ablations      # ~12-15 hrs (bump time!)
#    sbatch scripts/submit_hprc.sh full           # ~6-8 hrs  everything
# ============================================================

#SBATCH --job-name=thinkless
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --output=logs/thinkless_%j.out
#SBATCH --error=logs/thinkless_%j.err

# ---- Environment setup -----------------------------------------------------

# Create log directory
mkdir -p logs

# Compute nodes have NO internet. Force all tools to work offline.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export WANDB_MODE=disabled

# vLLM needs spawn (not fork) to avoid CUDA re-init error
export VLLM_WORKER_MULTIPROC_METHOD=spawn

# Load required modules (adjust versions to what is available on your cluster)
module purge
module load GCCcore/12.3.0
module load Python/3.11.3
module load CUDA/12.1.1
module load cuDNN/8.9.2.26-CUDA-12.1.1

# ---- Activate virtual environment -------------------------------------------
# IMPORTANT: Run 'bash scripts/setup_env.sh' on the login node FIRST.
# Compute nodes have no internet, so packages must be pre-installed.
VENV_DIR="$SCRATCH/thinkless_venv"

if [ ! -d "$VENV_DIR" ]; then
    echo "ERROR: Virtual environment not found at $VENV_DIR"
    echo "Run this on the login node first:"
    echo "  bash scripts/setup_env.sh"
    exit 1
fi

source "$VENV_DIR/bin/activate"
echo "Using virtual environment at $VENV_DIR"

# ---- Verify GPU access ------------------------------------------------------
echo ""
echo "============================================"
echo "  Job ID:     $SLURM_JOB_ID"
echo "  Node:       $SLURM_NODELIST"
echo "  GPU:        $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "  VRAM:       $(nvidia-smi --query-gpu=memory.total --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "  Python:     $(python --version)"
echo "  PyTorch:    $(python -c 'import torch; print(torch.__version__)' 2>/dev/null || echo 'not installed')"
echo "  CUDA avail: $(python -c 'import torch; print(torch.cuda.is_available())' 2>/dev/null || echo 'N/A')"
echo "============================================"
echo ""

# ---- Navigate to project directory ------------------------------------------
cd "$SLURM_SUBMIT_DIR" || exit 1

# ---- Determine run mode -----------------------------------------------------
MODE=${1:-"full"}

case "$MODE" in
    debug)
        echo "Running DEBUG mode (quick sanity check)..."
        echo "  Time needed: ~10 minutes"
        bash scripts/run_debug.sh
        ;;
    generate)
        echo "Running TRACE GENERATION only..."
        echo "  Time needed: ~1 to 2 hours"
        echo "  Output: data/traces/"
        python -m src.generate_traces \
            --config configs/default.yaml \
            --output data/traces/
        ;;
    pairs)
        echo "Running PAIR CONSTRUCTION only..."
        echo "  Time needed: ~5 minutes"
        echo "  Input:  data/traces/"
        echo "  Output: data/pairs/"
        python -m src.build_pairs \
            --config configs/default.yaml \
            --traces_dir data/traces/ \
            --output data/pairs/
        ;;
    train)
        echo "Running DPO TRAINING only..."
        echo "  Time needed: ~2 to 3 hours"
        echo "  Input:  data/pairs/train_pairs.jsonl"
        echo "  Output: outputs/thinkless/"
        python -m src.train_dpo \
            --config configs/default.yaml \
            --pairs_file data/pairs/train_pairs.jsonl
        ;;
    eval)
        echo "Running EVALUATION only..."
        echo "  Time needed: ~30 minutes"
        echo "  Input:  outputs/thinkless/"
        echo "  Output: results/"
        python -m src.evaluate \
            --config configs/default.yaml \
            --model_path outputs/thinkless/ \
            --run_name thinkless \
            --output results/
        ;;
    eval_baseline)
        echo "Running BASELINE EVALUATION (vanilla model, no adapter)..."
        echo "  Time needed: ~30 minutes"
        echo "  Output: results/"
        python -m src.evaluate \
            --config configs/default.yaml \
            --run_name vanilla \
            --output results/
        ;;
    eval_4k)
        echo "Running EVALUATION with max_new_tokens=4096..."
        echo "  Time needed: ~50-60 minutes"
        echo "  Input:  outputs/thinkless/"
        echo "  Output: results/"
        python -m src.evaluate \
            --config configs/default.yaml \
            --model_path outputs/thinkless/ \
            --run_name thinkless_4k \
            --max_new_tokens 4096 \
            --output results/
        ;;
    eval_baseline_4k)
        echo "Running BASELINE EVALUATION with max_new_tokens=4096..."
        echo "  Time needed: ~50-60 minutes"
        echo "  Output: results/"
        python -m src.evaluate \
            --config configs/default.yaml \
            --run_name vanilla_4k \
            --max_new_tokens 4096 \
            --output results/
        ;;
    plot)
        echo "Running PLOT GENERATION only..."
        echo "  Time needed: ~1 minute"
        python -m src.plot_results \
            --results_dir results/ \
            --output figures/
        ;;
    ablations)
        echo "Running ABLATION experiments..."
        echo "  Time needed: ~12 to 15 hours (use --time=16:00:00)"
        bash scripts/run_ablations.sh
        ;;
    full)
        echo "Running FULL pipeline..."
        echo "  Time needed: ~6 to 8 hours (use --time=08:00:00)"
        bash scripts/run_all.sh
        ;;
    *)
        echo "Unknown mode: $MODE"
        echo ""
        echo "Available modes:"
        echo "  debug            Quick sanity check (~10 min)"
        echo "  generate         Stage 1a: sample traces (~1-2 hrs)"
        echo "  pairs            Stage 1b: build preference pairs (~5 min)"
        echo "  train            Stage 2:  DPO training (~2-3 hrs)"
        echo "  eval             Stage 3:  evaluate ThinkLess model (~30 min)"
        echo "  eval_baseline    Evaluate vanilla baseline (~30 min)"
        echo "  eval_4k          Evaluate ThinkLess with 4096 tokens (~60 min)"
        echo "  eval_baseline_4k Evaluate vanilla with 4096 tokens (~60 min)"
        echo "  plot             Generate paper figures (~1 min)"
        echo "  ablations        Full ablation suite (~12-15 hrs)"
        echo "  full             Complete pipeline (~6-8 hrs)"
        exit 1
        ;;
esac

echo ""
echo "============================================"
echo "  Job $SLURM_JOB_ID completed at $(date)"
echo "============================================"
