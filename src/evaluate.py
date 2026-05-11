"""
Stage 3: Evaluate trained models on accuracy and token efficiency.

Uses vLLM for fast batched inference. For LoRA models, merges the adapter
first then loads the merged model into vLLM.

Usage:
    python -m src.evaluate --config configs/default.yaml \
        --model_path outputs/thinkless/ \
        --output results/
"""

import argparse
import json
import logging
import time
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Any, Optional

import numpy as np
from datasets import load_dataset
from tqdm import tqdm

from src.utils import (
    load_config,
    set_seed,
    format_prompt,
    extract_reasoning_and_answer,
    extract_answer_math,
    check_answer,
    save_jsonl,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def load_test_problems(dataset_name: str) -> List[Dict[str, Any]]:
    """Load test problems from GSM8K or MATH."""
    problems = []

    if dataset_name == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        for item in ds:
            gt_answer = item["answer"].split("####")[-1].strip()
            problems.append({
                "question": item["question"],
                "ground_truth": gt_answer,
                "dataset": "gsm8k",
            })

    elif dataset_name == "math":
        math_subjects = [
            "algebra", "counting_and_probability", "geometry",
            "intermediate_algebra", "number_theory", "prealgebra", "precalculus",
        ]
        for subject in math_subjects:
            ds = load_dataset("EleutherAI/hendrycks_math", subject, split="test")
            for item in ds:
                # Extract the boxed answer from the full solution text
                full_solution = item["solution"]
                gt_answer = extract_answer_math(full_solution)
                if gt_answer is None:
                    gt_answer = full_solution  # fallback to full text
                problems.append({
                    "question": item["problem"],
                    "ground_truth": gt_answer,
                    "dataset": "math",
                    "level": item.get("level", ""),
                    "type": subject,
                })

    logger.info(f"Loaded {len(problems)} test problems from {dataset_name}")
    return problems


def merge_lora_and_save(base_model_name: str, adapter_path: str, model_config: dict) -> str:
    """Merge LoRA adapter into base model and save to temp dir for vLLM."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    logger.info(f"Merging LoRA adapter from {adapter_path} into base model...")

    model_kwargs = {
        "torch_dtype": getattr(torch, model_config["torch_dtype"]),
        "device_map": "cpu",  # merge on CPU to save GPU memory for vLLM
    }

    try:
        model = AutoModelForCausalLM.from_pretrained(base_model_name, **model_kwargs)
    except (OSError, RuntimeError):
        model_kwargs["local_files_only"] = True
        model = AutoModelForCausalLM.from_pretrained(base_model_name, **model_kwargs)

    model = PeftModel.from_pretrained(model, adapter_path)
    model = model.merge_and_unload()

    # Save merged model to a temp directory
    merged_dir = str(Path(adapter_path) / "merged_for_vllm")
    Path(merged_dir).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(merged_dir)

    try:
        tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    except (OSError, RuntimeError):
        tokenizer = AutoTokenizer.from_pretrained(base_model_name, local_files_only=True)
    tokenizer.save_pretrained(merged_dir)

    logger.info(f"Merged model saved to {merged_dir}")

    # Free CPU memory
    del model
    import gc; gc.collect()

    return merged_dir


def evaluate_model(
    problems: List[Dict[str, Any]],
    eval_config: dict,
    model_name_or_path: str,
    max_problems: Optional[int] = None,
) -> Dict[str, Any]:
    """Run evaluation using vLLM for fast batched inference."""
    from vllm import LLM, SamplingParams

    if max_problems:
        problems = problems[:max_problems]

    # Build all prompts
    prompts = [format_prompt(p["question"], p["dataset"]) for p in problems]

    # Greedy decoding for evaluation
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=eval_config["max_new_tokens"],
    )

    logger.info(f"Running vLLM inference on {len(prompts)} problems...")
    start_time = time.time()

    # Scale max_model_len to fit prompt + generation tokens
    max_model_len = eval_config["max_new_tokens"] + 512  # 512 for prompt
    logger.info(f"vLLM max_model_len={max_model_len}, max_new_tokens={eval_config['max_new_tokens']}")

    llm = LLM(
        model=model_name_or_path,
        dtype="bfloat16",
        gpu_memory_utilization=0.90,
        max_model_len=max_model_len,
        trust_remote_code=True,
    )

    outputs = llm.generate(prompts, sampling_params)
    elapsed = time.time() - start_time
    logger.info(f"Inference complete in {elapsed:.0f}s ({len(prompts)/elapsed*3600:.0f} problems/hour)")

    # Process results
    results = []
    correct_count = 0
    total_tokens = 0

    for problem, output in zip(problems, outputs):
        completion = output.outputs[0]
        response = completion.text
        num_tokens = len(completion.token_ids)

        _, extracted_answer = extract_reasoning_and_answer(response, problem["dataset"])
        is_correct = check_answer(extracted_answer, problem["ground_truth"], problem["dataset"])

        result = {
            "question": problem["question"],
            "ground_truth": problem["ground_truth"],
            "response": response,
            "extracted_answer": extracted_answer,
            "is_correct": is_correct,
            "num_tokens": num_tokens,
            "dataset": problem["dataset"],
        }

        if "level" in problem:
            result["level"] = problem["level"]
        if "type" in problem:
            result["type"] = problem["type"]

        results.append(result)
        if is_correct:
            correct_count += 1
        total_tokens += num_tokens

    # Free vLLM GPU memory
    del llm
    import gc, torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Compute metrics
    accuracy = correct_count / len(results) if results else 0.0
    avg_tokens = total_tokens / len(results) if results else 0.0
    token_list = [r["num_tokens"] for r in results]

    metrics = {
        "accuracy": accuracy,
        "correct": correct_count,
        "total": len(results),
        "avg_tokens": avg_tokens,
        "median_tokens": float(np.median(token_list)) if token_list else 0.0,
        "std_tokens": float(np.std(token_list)) if token_list else 0.0,
        "min_tokens": min(token_list) if token_list else 0,
        "max_tokens": max(token_list) if token_list else 0,
        "total_tokens": total_tokens,
        "inference_time_seconds": elapsed,
    }

    return {"results": results, "metrics": metrics}


def difficulty_stratified_analysis(
    results: List[Dict[str, Any]],
    baseline_results: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Stratify results by difficulty (easy / medium / hard)."""
    token_counts = [r["num_tokens"] for r in results]
    p33 = np.percentile(token_counts, 33)
    p66 = np.percentile(token_counts, 66)

    strata = {"easy": [], "medium": [], "hard": []}

    for r in results:
        if r["num_tokens"] <= p33:
            strata["easy"].append(r)
        elif r["num_tokens"] <= p66:
            strata["medium"].append(r)
        else:
            strata["hard"].append(r)

    analysis = {}
    for level, level_results in strata.items():
        if level_results:
            correct = sum(1 for r in level_results if r["is_correct"])
            tokens = [r["num_tokens"] for r in level_results]
            analysis[level] = {
                "count": len(level_results),
                "accuracy": correct / len(level_results),
                "avg_tokens": float(np.mean(tokens)),
                "median_tokens": float(np.median(tokens)),
            }

    return analysis


def main():
    parser = argparse.ArgumentParser(description="Evaluate ThinkLess models")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--model_path", type=str, default=None,
                        help="Path to LoRA adapter (None for vanilla baseline)")
    parser.add_argument("--output", type=str, default="results/")
    parser.add_argument("--dataset", type=str, default=None,
                        help="Specific dataset to evaluate (gsm8k or math)")
    parser.add_argument("--max_problems", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=None,
                        help="Override max_new_tokens from config (e.g. 4096)")
    parser.add_argument("--run_name", type=str, default="thinkless",
                        help="Name for this evaluation run")
    args = parser.parse_args()

    config = load_config(args.config)
    eval_config = config["evaluation"]

    # Apply CLI overrides
    if args.max_new_tokens:
        logger.info(f"Overriding max_new_tokens: {eval_config['max_new_tokens']} -> {args.max_new_tokens}")
        eval_config["max_new_tokens"] = args.max_new_tokens
    model_config = config["model"]
    set_seed(config["training"]["seed"])

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Determine model path for vLLM
    if args.model_path and Path(args.model_path).exists():
        # Merge LoRA adapter and get path to merged model
        logger.info(f"Loading ThinkLess model from {args.model_path}")
        model_name_or_path = merge_lora_and_save(
            model_config["name"], args.model_path, model_config
        )
    else:
        # Vanilla baseline: use base model directly
        logger.info("Evaluating vanilla baseline (no adapter)")
        model_name_or_path = model_config["name"]

    # Evaluate on each dataset
    datasets_to_eval = [args.dataset] if args.dataset else eval_config["datasets"]
    all_metrics = {}

    for dataset_name in datasets_to_eval:
        logger.info(f"\n{'='*60}")
        logger.info(f"Evaluating on: {dataset_name}")
        logger.info(f"{'='*60}")

        problems = load_test_problems(dataset_name)
        eval_output = evaluate_model(
            problems, eval_config, model_name_or_path,
            max_problems=args.max_problems,
        )

        metrics = eval_output["metrics"]
        results = eval_output["results"]

        # Print metrics
        logger.info(f"\n--- Results for {dataset_name} ---")
        logger.info(f"  Accuracy:      {metrics['accuracy']:.2%} ({metrics['correct']}/{metrics['total']})")
        logger.info(f"  Avg tokens:    {metrics['avg_tokens']:.0f}")
        logger.info(f"  Median tokens: {metrics['median_tokens']:.0f}")
        logger.info(f"  Std tokens:    {metrics['std_tokens']:.0f}")

        # Difficulty stratified analysis
        strat = difficulty_stratified_analysis(results)
        logger.info(f"\n--- Difficulty Stratified Analysis ---")
        for level, level_metrics in strat.items():
            logger.info(
                f"  {level:8s}: acc={level_metrics['accuracy']:.2%}, "
                f"avg_tok={level_metrics['avg_tokens']:.0f}, "
                f"n={level_metrics['count']}"
            )

        # Save detailed results
        results_file = output_dir / f"{args.run_name}_{dataset_name}_results.jsonl"
        save_jsonl(results, str(results_file))

        # Save metrics
        all_metrics[dataset_name] = {
            "metrics": metrics,
            "difficulty_analysis": strat,
        }

    # Save combined metrics
    metrics_file = output_dir / f"{args.run_name}_metrics.json"
    with open(metrics_file, "w") as f:
        json.dump(all_metrics, f, indent=2, default=str)
    logger.info(f"\nMetrics saved to {metrics_file}")

    # Print summary table
    logger.info(f"\n{'='*60}")
    logger.info(f"SUMMARY: {args.run_name}")
    logger.info(f"{'='*60}")
    logger.info(f"{'Dataset':<12} {'Accuracy':>10} {'Avg Tokens':>12} {'Median':>10}")
    logger.info(f"{'':-<48}")
    for ds, data in all_metrics.items():
        m = data["metrics"]
        logger.info(
            f"{ds:<12} {m['accuracy']:>9.2%} {m['avg_tokens']:>12.0f} {m['median_tokens']:>10.0f}"
        )


if __name__ == "__main__":
    main()
