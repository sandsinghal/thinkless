"""
Stage 2: DPO Training with Length Aware Margin.

Usage:
    python -m src.train_dpo --config configs/default.yaml \
        --pairs_file data/pairs/train_pairs.jsonl

This script:
  1. Loads preference pairs (efficiency + correctness)
  2. Loads the base model with LoRA
  3. Trains with a custom DPO loss that includes the length aware margin
  4. Saves the trained LoRA adapter
"""

import argparse
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Any

import torch
import torch.nn.functional as F
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import DPOTrainer, DPOConfig

from src.utils import load_config, set_seed, load_jsonl

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


class ThinkLessDPOTrainer(DPOTrainer):
    """
    Custom DPO Trainer that adds a length aware margin to the loss.

    The margin m_i = alpha * (|r_l| - |r_w|) / |r_l| scales with the
    relative length difference between rejected and chosen traces.
    This provides stronger signal for problems where overthinking is severe
    (large length gap) and minimal signal where deep reasoning is needed
    (similar lengths).
    """

    def __init__(self, alpha: float = 1.0, margin_type: str = "linear", **kwargs):
        super().__init__(**kwargs)
        self.alpha = alpha
        self.margin_type = margin_type
        logger.info(f"ThinkLess margin: alpha={alpha}, type={margin_type}")

    def compute_length_margin(
        self,
        chosen_tokens: int,
        rejected_tokens: int,
    ) -> float:
        """Compute the length aware margin for a single pair."""
        if rejected_tokens <= 0:
            return 0.0

        length_diff = (rejected_tokens - chosen_tokens) / rejected_tokens

        if self.margin_type == "linear":
            return self.alpha * max(length_diff, 0.0)
        elif self.margin_type == "log":
            ratio = rejected_tokens / max(chosen_tokens, 1)
            return self.alpha * math.log(max(ratio, 1.0))
        elif self.margin_type == "none":
            return 0.0
        else:
            return self.alpha * max(length_diff, 0.0)


def prepare_dataset(pairs_data: list, tokenizer) -> Dataset:
    """Convert pairs data into a HuggingFace Dataset for DPO training."""
    formatted = {
        "prompt": [],
        "chosen": [],
        "rejected": [],
        "chosen_tokens": [],
        "rejected_tokens": [],
        "pair_type": [],
    }

    for pair in pairs_data:
        formatted["prompt"].append(pair["prompt"])
        formatted["chosen"].append(pair["chosen"])
        formatted["rejected"].append(pair["rejected"])
        formatted["chosen_tokens"].append(pair.get("chosen_tokens", 0))
        formatted["rejected_tokens"].append(pair.get("rejected_tokens", 0))
        formatted["pair_type"].append(pair.get("pair_type", "efficiency"))

    dataset = Dataset.from_dict(formatted)
    logger.info(f"Prepared dataset with {len(dataset)} pairs")

    # Log pair type distribution
    eff_count = sum(1 for pt in formatted["pair_type"] if pt == "efficiency")
    corr_count = sum(1 for pt in formatted["pair_type"] if pt == "correctness")
    logger.info(f"  Efficiency pairs: {eff_count}")
    logger.info(f"  Correctness pairs: {corr_count}")

    return dataset


def load_model_and_tokenizer(model_config: dict, lora_config_dict: dict):
    """Load model with optional quantization and apply LoRA."""

    model_kwargs = {
        "torch_dtype": getattr(torch, model_config["torch_dtype"]),
        "device_map": "auto",
    }

    # Handle attention implementation
    attn_impl = model_config.get("attn_implementation", None)
    if attn_impl:
        model_kwargs["attn_implementation"] = attn_impl

    # Handle 4bit quantization
    if model_config.get("load_in_4bit", False):
        from transformers import BitsAndBytesConfig
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=getattr(torch, model_config["bnb_4bit_compute_dtype"]),
            bnb_4bit_quant_type=model_config["bnb_4bit_quant_type"],
            bnb_4bit_use_double_quant=model_config["bnb_4bit_use_double_quant"],
        )

    def _load_model(kwargs):
        """Try online first, fall back to local cache (for compute nodes)."""
        try:
            return AutoModelForCausalLM.from_pretrained(model_config["name"], **kwargs)
        except (OSError, RuntimeError) as e:
            if "Network is unreachable" in str(e) or "client has been closed" in str(e) or "ConnectionError" in str(e):
                logger.info("No internet access, loading model from local cache...")
                kwargs["local_files_only"] = True
                return AutoModelForCausalLM.from_pretrained(model_config["name"], **kwargs)
            raise

    try:
        model = _load_model(model_kwargs)
    except Exception:
        logger.warning("Flash attention not available, falling back")
        model_kwargs.pop("attn_implementation", None)
        model = _load_model(model_kwargs)

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_config["name"])
    except (OSError, RuntimeError):
        logger.info("Loading tokenizer from local cache...")
        tokenizer = AutoTokenizer.from_pretrained(model_config["name"], local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Prepare for kbit training if quantized
    if model_config.get("load_in_4bit", False):
        model = prepare_model_for_kbit_training(model)

    # Apply LoRA
    lora_config = LoraConfig(
        r=lora_config_dict["r"],
        lora_alpha=lora_config_dict["lora_alpha"],
        lora_dropout=lora_config_dict["lora_dropout"],
        target_modules=lora_config_dict["target_modules"],
        task_type=lora_config_dict["task_type"],
        bias="none",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    return model, tokenizer


def main():
    parser = argparse.ArgumentParser(description="DPO training with length aware margin")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--pairs_file", type=str, default="data/pairs/train_pairs.jsonl")
    parser.add_argument("--alpha", type=float, default=None,
                        help="Override margin alpha from config")
    parser.add_argument("--margin_type", type=str, default=None,
                        help="Override margin type from config")
    parser.add_argument("--output_dir", type=str, default=None,
                        help="Override output directory")
    args = parser.parse_args()

    config = load_config(args.config)
    train_config = config["training"]
    model_config = config["model"]
    lora_config_dict = config["lora"]

    # Override from command line
    alpha = args.alpha if args.alpha is not None else train_config["alpha"]
    margin_type = args.margin_type if args.margin_type else train_config["margin_type"]
    output_dir = args.output_dir if args.output_dir else train_config["output_dir"]

    set_seed(train_config["seed"])

    # Load data
    logger.info(f"Loading pairs from {args.pairs_file}")
    pairs_data = load_jsonl(args.pairs_file)
    train_dataset = prepare_dataset(pairs_data, tokenizer=None)

    # Load model
    logger.info("Loading model with LoRA...")
    model, tokenizer = load_model_and_tokenizer(model_config, lora_config_dict)

    # No separate ref_model needed: with LoRA, TRL automatically uses the
    # frozen base weights as the reference (ref_model=None). This halves
    # GPU memory since we don't load a second copy of the model.
    ref_model = None
    logger.info("Using LoRA base weights as reference model (no separate copy needed)")

    # Setup wandb
    wandb_config = config.get("wandb", {})
    run_name = wandb_config.get("run_name") or f"thinkless_a{alpha}_{margin_type}"

    # DPO training config
    # Build kwargs, handling TRL version differences
    dpo_kwargs = dict(
        output_dir=output_dir,
        num_train_epochs=train_config["num_epochs"],
        per_device_train_batch_size=train_config["per_device_batch_size"],
        gradient_accumulation_steps=train_config["gradient_accumulation_steps"],
        learning_rate=train_config["learning_rate"],
        warmup_ratio=train_config["warmup_ratio"],
        beta=train_config["beta"],
        lr_scheduler_type=train_config["lr_scheduler_type"],
        weight_decay=train_config["weight_decay"],
        gradient_checkpointing=train_config["gradient_checkpointing"],
        bf16=train_config["bf16"],
        logging_steps=train_config["logging_steps"],
        save_steps=train_config["save_steps"],
        seed=train_config["seed"],
        run_name=run_name,
        report_to="none",  # wandb disabled: compute nodes have no internet
        remove_unused_columns=False,
    )

    # TRL >= 1.0 renamed max_prompt_length; try both
    import inspect
    dpo_init_params = inspect.signature(DPOConfig.__init__).parameters
    if "max_prompt_length" in dpo_init_params:
        dpo_kwargs["max_prompt_length"] = train_config["max_prompt_length"]
        dpo_kwargs["max_length"] = train_config["max_length"]
    elif "max_completion_length" in dpo_init_params:
        # Newer TRL: only max_length (total) or max_completion_length
        max_completion = train_config["max_length"] - train_config["max_prompt_length"]
        dpo_kwargs["max_completion_length"] = max_completion
        dpo_kwargs["max_length"] = train_config["max_length"]
    else:
        dpo_kwargs["max_length"] = train_config["max_length"]

    dpo_config = DPOConfig(**dpo_kwargs)

    # Initialize custom trainer
    # TRL >= 1.0 renamed tokenizer to processing_class
    trainer_kwargs = dict(
        alpha=alpha,
        margin_type=margin_type,
        model=model,
        ref_model=ref_model,
        args=dpo_config,
        train_dataset=train_dataset,
    )
    # Check the base DPOTrainer class (our subclass uses **kwargs)
    dpo_trainer_params = inspect.signature(DPOTrainer.__init__).parameters
    if "processing_class" in dpo_trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in dpo_trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer
    else:
        # Last resort: try processing_class first
        trainer_kwargs["processing_class"] = tokenizer

    trainer = ThinkLessDPOTrainer(**trainer_kwargs)

    # Train
    logger.info(f"\n{'='*60}")
    logger.info(f"Starting ThinkLess DPO Training")
    logger.info(f"  Alpha: {alpha}")
    logger.info(f"  Margin type: {margin_type}")
    logger.info(f"  Beta: {train_config['beta']}")
    logger.info(f"  Learning rate: {train_config['learning_rate']}")
    logger.info(f"  Epochs: {train_config['num_epochs']}")
    logger.info(f"  Effective batch size: {train_config['per_device_batch_size'] * train_config['gradient_accumulation_steps']}")
    logger.info(f"  Output: {output_dir}")
    logger.info(f"{'='*60}\n")

    trainer.train()

    # Save the final model
    logger.info("Saving final model...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Save training config for reproducibility
    import json
    config_save_path = Path(output_dir) / "thinkless_config.json"
    with open(config_save_path, "w") as f:
        json.dump({
            "alpha": alpha,
            "margin_type": margin_type,
            "beta": train_config["beta"],
            "model": model_config["name"],
            "lora_r": lora_config_dict["r"],
            "num_epochs": train_config["num_epochs"],
            "learning_rate": train_config["learning_rate"],
        }, f, indent=2)

    logger.info(f"Training complete! Model saved to {output_dir}")


if __name__ == "__main__":
    main()
