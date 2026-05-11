#!/bin/bash
# ============================================================
#  ThinkLess: Environment Setup (run on LOGIN node only)
#
#  Run this ONCE before submitting any jobs:
#    bash scripts/setup_env.sh
#
#  Login nodes have internet access; compute nodes do not.
# ============================================================

set -e

echo "============================================"
echo " ThinkLess: Setting up environment"
echo " (run this on the login node)"
echo "============================================"

# Load modules
module purge
module load GCCcore/12.3.0
module load Python/3.11.3
module load CUDA/12.1.1
module load cuDNN/8.9.2.26-CUDA-12.1.1

VENV_DIR="$SCRATCH/thinkless_venv"

if [ -d "$VENV_DIR" ]; then
    echo "Existing venv found at $VENV_DIR"
    read -p "Delete and recreate? (y/N): " CONFIRM
    if [ "$CONFIRM" = "y" ] || [ "$CONFIRM" = "Y" ]; then
        rm -rf "$VENV_DIR"
        echo "Removed old venv."
    else
        echo "Keeping existing venv. Activating and updating packages..."
        source "$VENV_DIR/bin/activate"
        pip install --upgrade pip
        pip install -r requirements.txt
        echo ""
        echo "Done! You can now submit jobs."
        exit 0
    fi
fi

echo "Creating virtual environment at $VENV_DIR ..."
python -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"

echo "Upgrading pip..."
pip install --upgrade pip

echo "Installing requirements..."
pip install -r requirements.txt

echo ""
echo "Verifying installation..."
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}')"
python -c "import transformers; print(f'Transformers {transformers.__version__}')"
python -c "import trl; print(f'TRL {trl.__version__}')"
python -c "import peft; print(f'PEFT {peft.__version__}')"

echo ""
echo "============================================"
echo " Downloading model and datasets"
echo " (compute nodes have no internet)"
echo "============================================"

echo "Downloading DeepSeek-R1-Distill-Qwen-1.5B model..."
python -c "
from transformers import AutoModelForCausalLM, AutoTokenizer
name = 'deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B'
print('  Tokenizer...')
AutoTokenizer.from_pretrained(name)
print('  Model weights...')
AutoModelForCausalLM.from_pretrained(name, torch_dtype='auto')
print('  Model cached.')
"

echo "Downloading GSM8K dataset..."
python -c "
from datasets import load_dataset
ds = load_dataset('openai/gsm8k', 'main')
print(f'  GSM8K: {len(ds[\"train\"])} train, {len(ds[\"test\"])} test')
"

echo "Downloading MATH dataset..."
python -c "
from datasets import load_dataset
ds = load_dataset('hendrycks/competition_math')
print(f'  MATH: {len(ds[\"train\"])} train, {len(ds[\"test\"])} test')
"

echo ""
echo "============================================"
echo " Setup complete!"
echo " Venv:   $VENV_DIR"
echo " Cache:  ~/.cache/huggingface/"
echo ""
echo " Now submit jobs with:"
echo "   sbatch scripts/submit_hprc.sh debug"
echo "============================================"
