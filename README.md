# ThinkLess: Efficient Reasoning via Length-Contrastive DPO

**ThinkLess** uses Direct Preference Optimization (DPO) with a length-aware margin to teach reasoning models to prefer short correct chain-of-thought traces over long correct ones. The result is a Pareto improvement: higher accuracy *and* fewer tokens.

## Results

| Configuration | GSM8K Acc. | GSM8K Tokens | MATH Acc. | MATH Tokens |
|---------------|-----------|-------------|----------|------------|
| Vanilla @2048 | 58.45% | 1,653 | 32.50% | 1,871 |
| **ThinkLess @2048** | **74.15%** | **1,049** | **45.58%** | **1,662** |
| Vanilla @4096 | 58.61% | 2,830 | 41.08% | 3,248 |
| **ThinkLess @4096** | **75.21%** | **1,538** | **48.64%** | **2,721** |

**+15.7pp accuracy with 37% fewer tokens on GSM8K.** Base model: DeepSeek-R1-Distill-Qwen-1.5B.

<p align="center">
  <img src="figures/fig1_pareto.png" width="90%" alt="Pareto frontier showing ThinkLess dominates vanilla baseline">
</p>

## Method

1. **Trace Sampling**: Sample K=16 reasoning traces per problem from the base model (temperature=0.7)
2. **Length-Contrastive Pair Construction**: Pair the shortest correct trace (chosen) against longer correct traces (rejected). Both sides are correct; the only signal is length.
3. **DPO with Length-Aware Margin**: Fine-tune with a margin that scales with the relative length difference:

   `m_i = α · (|r_l| − |r_w|) / |r_l|` where `α = 0.5`

   Larger length gaps receive stronger optimization pressure.

## Quick Start

### Prerequisites

- 1x NVIDIA A100 GPU (40GB+ VRAM)
- Python 3.11+
- CUDA 12.1+

### Installation

```bash
pip install -r requirements.txt
```

### Running the Pipeline

```bash
# Debug run (verify everything works, ~10 min)
bash scripts/run_debug.sh

# Full pipeline (data generation + training + evaluation, ~6-8 hrs)
bash scripts/run_all.sh
```

### Individual Stages

```bash
# Stage 1a: Generate traces
python -m src.generate_traces --config configs/default.yaml --output data/traces/

# Stage 1b: Build preference pairs
python -m src.build_pairs --config configs/default.yaml --traces_dir data/traces/ --output data/pairs/

# Stage 2: DPO training
python -m src.train_dpo --config configs/default.yaml --pairs_file data/pairs/train_pairs.jsonl

# Stage 3: Evaluate
python -m src.evaluate --config configs/default.yaml --model_path outputs/thinkless/ --run_name thinkless --output results/

# Generate plots
python -m src.plot_results --results_dir results/ --output figures/
```

### HPRC (TAMU Grace Cluster)

```bash
# Setup environment (run once on login node)
bash scripts/setup_env.sh

# Submit individual stages
sbatch scripts/submit_hprc.sh generate
sbatch scripts/submit_hprc.sh pairs
sbatch scripts/submit_hprc.sh train
sbatch scripts/submit_hprc.sh eval
sbatch scripts/submit_hprc.sh plot
```

## Project Structure

```
thinkless/
├── configs/
│   ├── default.yaml              # 1.5B model config
│   └── 7b_qlora.yaml             # 7B QLoRA config (future)
├── src/
│   ├── generate_traces.py        # Stage 1a: sample traces via vLLM
│   ├── build_pairs.py            # Stage 1b: construct length-contrastive pairs
│   ├── train_dpo.py              # Stage 2: DPO with length-aware margin (LoRA)
│   ├── evaluate.py               # Stage 3: accuracy + token evaluation
│   ├── plot_results.py           # Generate paper figures
│   └── utils.py                  # Answer extraction, normalization, I/O
├── scripts/
│   ├── submit_hprc.sh            # SLURM job script for TAMU Grace
│   ├── setup_env.sh              # Environment setup for cluster
│   ├── run_all.sh                # Full pipeline
│   ├── run_debug.sh              # Quick sanity check
│   ├── run_ablations.sh          # Ablation experiments
│   ├── generate_all_plots.py     # Comprehensive figure generation
│   ├── fix_math_traces.py        # Re-score MATH traces with fixed extraction
│   └── rescore_results.py        # Re-score results with updated answer matching
├── report/
│   ├── main.tex                  # NeurIPS workshop format report
│   └── neurips_2024.sty          # Style file
├── figures/                      # Generated plots (PDF + PNG)
├── results/                      # Evaluation metrics (JSON)
├── requirements.txt
└── README.md
```

## Key Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `alpha` | 0.5 | Length-aware margin scaling coefficient |
| `beta` | 0.1 | DPO temperature |
| `K` | 16 | Traces sampled per problem |
| `lora_r` | 64 | LoRA rank |
| `lora_alpha` | 128 | LoRA alpha |
| `lr` | 5e-7 | Learning rate |
| `epochs` | 3 | Training epochs |
| `temperature` | 0.7 | Sampling temperature for trace generation |

## Citation

```bibtex
@article{singhal2026thinkless,
  title={ThinkLess: Efficient Reasoning via Length-Contrastive DPO},
  author={Singhal, Shivam},
  year={2026}
}
```

## Acknowledgments

This project was developed for CSCE 642 (Reinforcement Learning) at Texas A&M University. Compute resources provided by the TAMU High Performance Research Computing (HPRC) Grace cluster.
