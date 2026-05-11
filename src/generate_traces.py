"""
Stage 1a: Generate K reasoning traces per problem from the base model.

Uses vLLM for high-throughput generation (~20-50x faster than HF generate).

Usage:
    python -m src.generate_traces --config configs/default.yaml --output data/traces/
"""

import argparse
import logging
import time
from pathlib import Path
from typing import List, Dict, Any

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


def load_dataset_problems(dataset_name: str, split: str = "train") -> List[Dict[str, Any]]:
    """Load problems from GSM8K or MATH datasets."""
    problems = []

    if dataset_name == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split=split)
        for item in ds:
            solution = item["answer"]
            gt_answer = solution.split("####")[-1].strip()
            problems.append({
                "question": item["question"],
                "ground_truth": gt_answer,
                "dataset": "gsm8k",
                "full_solution": solution,
            })

    elif dataset_name == "math":
        math_subjects = [
            "algebra", "counting_and_probability", "geometry",
            "intermediate_algebra", "number_theory", "prealgebra", "precalculus",
        ]
        for subject in math_subjects:
            ds = load_dataset("EleutherAI/hendrycks_math", subject, split=split)
            for item in ds:
                # Extract the boxed answer from the full solution text
                # The raw solution is a paragraph; we need just the \boxed{} answer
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

    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    logger.info(f"Loaded {len(problems)} problems from {dataset_name} ({split})")
    return problems


def main():
    parser = argparse.ArgumentParser(description="Generate reasoning traces")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--output", type=str, default="data/traces/")
    parser.add_argument("--dataset", type=str, default=None,
                        help="Override dataset (gsm8k or math). If not set, uses config.")
    parser.add_argument("--max_problems", type=int, default=None,
                        help="Limit number of problems (for debugging)")
    parser.add_argument("--resume_from", type=int, default=0,
                        help="Resume from problem index")
    args = parser.parse_args()

    config = load_config(args.config)
    gen_config = config["generation"]
    model_config = config["model"]

    set_seed(gen_config["seed"])

    # ---- Load model with vLLM ----
    from vllm import LLM, SamplingParams

    logger.info(f"Loading model with vLLM: {model_config['name']}")

    # vLLM auto-detects GPU memory and optimizes batch scheduling
    llm = LLM(
        model=model_config["name"],
        dtype="bfloat16",
        gpu_memory_utilization=0.90,  # use 90% of 40GB
        max_model_len=2560,           # prompt (512) + generation (2048)
        seed=gen_config["seed"],
        trust_remote_code=True,
    )

    # Also load a tokenizer for token counting
    from transformers import AutoTokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_config["name"])
    except (OSError, RuntimeError):
        tokenizer = AutoTokenizer.from_pretrained(model_config["name"], local_files_only=True)

    sampling_params = SamplingParams(
        n=gen_config["num_samples_per_problem"],  # K samples per prompt
        temperature=gen_config["temperature"],
        top_p=gen_config["top_p"],
        max_tokens=gen_config["max_new_tokens"],
        seed=gen_config["seed"],
    )

    logger.info(f"vLLM loaded. Sampling params: K={gen_config['num_samples_per_problem']}, "
                f"temp={gen_config['temperature']}, max_tokens={gen_config['max_new_tokens']}")

    # ---- Process datasets ----
    datasets_to_process = [args.dataset] if args.dataset else gen_config["datasets"]

    for dataset_name in datasets_to_process:
        logger.info(f"\n{'='*60}")
        logger.info(f"Processing dataset: {dataset_name}")
        logger.info(f"{'='*60}")

        problems = load_dataset_problems(dataset_name, split="train")

        if args.max_problems:
            problems = problems[:args.max_problems]

        if args.resume_from > 0:
            problems = problems[args.resume_from:]
            logger.info(f"Resuming from problem index {args.resume_from}")

        output_dir = Path(args.output)
        output_file = output_dir / f"{dataset_name}_traces.jsonl"
        output_dir.mkdir(parents=True, exist_ok=True)

        # Build all prompts upfront
        prompts = []
        for problem in problems:
            prompt = format_prompt(problem["question"], problem["dataset"])
            prompts.append(prompt)

        logger.info(f"Generating {gen_config['num_samples_per_problem']} traces each "
                     f"for {len(prompts)} problems...")
        logger.info(f"Total generations: {len(prompts) * gen_config['num_samples_per_problem']}")

        # vLLM handles all batching and scheduling internally
        start_time = time.time()
        outputs = llm.generate(prompts, sampling_params)
        elapsed = time.time() - start_time

        logger.info(f"Generation complete in {elapsed:.0f}s "
                     f"({len(prompts)/elapsed*3600:.0f} problems/hour)")

        # Process outputs
        results = []
        for idx, (problem, output) in enumerate(zip(problems, outputs)):
            dataset = problem["dataset"]
            prompt = prompts[idx]

            trace_data = []
            for i, completion in enumerate(output.outputs):
                trace = completion.text
                reasoning, extracted_answer = extract_reasoning_and_answer(trace, dataset)
                is_correct = check_answer(extracted_answer, problem["ground_truth"], dataset)
                num_tokens = len(completion.token_ids)

                trace_data.append({
                    "trace_id": i,
                    "trace": trace,
                    "extracted_answer": extracted_answer,
                    "is_correct": is_correct,
                    "num_tokens": num_tokens,
                })

            num_correct = sum(1 for t in trace_data if t["is_correct"])

            result = {
                "question": problem["question"],
                "ground_truth": problem["ground_truth"],
                "dataset": dataset,
                "prompt": prompt,
                "num_traces": len(trace_data),
                "num_correct": num_correct,
                "pass_rate": num_correct / len(trace_data) if trace_data else 0.0,
                "traces": trace_data,
                "problem_idx": idx + args.resume_from,
            }

            if "level" in problem:
                result["level"] = problem["level"]
            if "type" in problem:
                result["type"] = problem["type"]

            results.append(result)

        # Save results
        save_jsonl(results, str(output_file))

        # Print summary
        total_traces = sum(r["num_traces"] for r in results)
        total_correct = sum(r["num_correct"] for r in results)
        avg_pass_rate = sum(r["pass_rate"] for r in results) / len(results) if results else 0

        logger.info(f"\n--- Summary for {dataset_name} ---")
        logger.info(f"Problems processed: {len(results)}")
        logger.info(f"Total traces: {total_traces}")
        logger.info(f"Total correct: {total_correct}")
        logger.info(f"Average pass rate: {avg_pass_rate:.2%}")
        logger.info(f"Output saved to: {output_file}")


if __name__ == "__main__":
    main()
