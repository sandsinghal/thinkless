"""
Stage 1b: Construct length contrastive preference pairs from generated traces.

Usage:
    python -m src.build_pairs --config configs/default.yaml \
        --traces_dir data/traces/ --output data/pairs/

This script:
  1. Loads generated traces (with correctness labels)
  2. For each problem with >=2 correct traces, builds efficiency pairs:
       preferred = shortest correct, rejected = longest correct
  3. Builds correctness pairs: preferred = correct, rejected = incorrect
  4. Mixes at ratio rho and saves as DPO-ready JSONL
"""

import argparse
import logging
import random
from pathlib import Path
from typing import List, Dict, Any, Tuple

from src.utils import load_config, set_seed, load_jsonl, save_jsonl

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def build_efficiency_pairs(
    problem: Dict[str, Any],
    pair_config: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Build efficiency pairs for a single problem.
    Preferred = shortest correct trace, Rejected = longest correct trace.
    """
    traces = problem["traces"]
    correct_traces = [t for t in traces if t["is_correct"]]

    if len(correct_traces) < pair_config["min_correct_traces"]:
        return []

    # Sort by token count
    correct_traces.sort(key=lambda t: t["num_tokens"])

    shortest = correct_traces[0]
    longest = correct_traces[-1]

    # Check minimum length ratio
    min_ratio = pair_config.get("min_length_ratio", 1.0)
    if longest["num_tokens"] < shortest["num_tokens"] * min_ratio:
        return []

    # Build the primary efficiency pair
    pair = {
        "prompt": problem["prompt"],
        "question": problem["question"],
        "ground_truth": problem["ground_truth"],
        "dataset": problem["dataset"],
        "chosen": shortest["trace"],
        "rejected": longest["trace"],
        "chosen_tokens": shortest["num_tokens"],
        "rejected_tokens": longest["num_tokens"],
        "length_ratio": longest["num_tokens"] / max(shortest["num_tokens"], 1),
        "pair_type": "efficiency",
    }

    pairs = [pair]

    # Optionally add more pairs (shortest vs median, etc.)
    max_pairs = pair_config.get("max_pairs_per_problem", 1)
    if max_pairs > 1 and len(correct_traces) >= 3:
        # shortest vs median
        median_idx = len(correct_traces) // 2
        median_trace = correct_traces[median_idx]

        if median_trace["num_tokens"] >= shortest["num_tokens"] * min_ratio:
            pairs.append({
                "prompt": problem["prompt"],
                "question": problem["question"],
                "ground_truth": problem["ground_truth"],
                "dataset": problem["dataset"],
                "chosen": shortest["trace"],
                "rejected": median_trace["trace"],
                "chosen_tokens": shortest["num_tokens"],
                "rejected_tokens": median_trace["num_tokens"],
                "length_ratio": median_trace["num_tokens"] / max(shortest["num_tokens"], 1),
                "pair_type": "efficiency",
            })

    return pairs[:max_pairs]


def build_correctness_pairs(
    problem: Dict[str, Any],
    max_pairs: int = 1,
) -> List[Dict[str, Any]]:
    """
    Build correctness pairs for a single problem.
    Preferred = any correct trace, Rejected = any incorrect trace.
    """
    traces = problem["traces"]
    correct_traces = [t for t in traces if t["is_correct"]]
    incorrect_traces = [t for t in traces if not t["is_correct"]]

    if not correct_traces or not incorrect_traces:
        return []

    pairs = []
    for _ in range(min(max_pairs, len(correct_traces), len(incorrect_traces))):
        chosen = random.choice(correct_traces)
        rejected = random.choice(incorrect_traces)

        pairs.append({
            "prompt": problem["prompt"],
            "question": problem["question"],
            "ground_truth": problem["ground_truth"],
            "dataset": problem["dataset"],
            "chosen": chosen["trace"],
            "rejected": rejected["trace"],
            "chosen_tokens": chosen["num_tokens"],
            "rejected_tokens": rejected["num_tokens"],
            "length_ratio": rejected["num_tokens"] / max(chosen["num_tokens"], 1),
            "pair_type": "correctness",
        })

    return pairs


def build_all_pairs(
    traces_data: List[Dict[str, Any]],
    pair_config: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Build all preference pairs from trace data.
    Returns (pairs, statistics).
    """
    rho = pair_config["correctness_to_efficiency_ratio"]
    max_pairs = pair_config.get("max_pairs_per_problem", 3)

    all_efficiency_pairs = []
    all_correctness_pairs = []
    stats = {
        "total_problems": len(traces_data),
        "problems_with_efficiency_pairs": 0,
        "problems_with_correctness_pairs": 0,
        "efficiency_pairs": 0,
        "correctness_pairs": 0,
        "skipped_no_correct": 0,
        "skipped_low_ratio": 0,
    }

    for problem in traces_data:
        # Efficiency pairs
        eff_pairs = build_efficiency_pairs(problem, pair_config)
        if eff_pairs:
            all_efficiency_pairs.extend(eff_pairs)
            stats["problems_with_efficiency_pairs"] += 1
            stats["efficiency_pairs"] += len(eff_pairs)
        else:
            num_correct = sum(1 for t in problem["traces"] if t["is_correct"])
            if num_correct < pair_config["min_correct_traces"]:
                stats["skipped_no_correct"] += 1
            else:
                stats["skipped_low_ratio"] += 1

        # Correctness pairs
        corr_pairs = build_correctness_pairs(problem, max_pairs=max_pairs)
        if corr_pairs:
            all_correctness_pairs.extend(corr_pairs)
            stats["problems_with_correctness_pairs"] += 1
            stats["correctness_pairs"] += len(corr_pairs)

    # Mix at ratio rho
    # rho = fraction of correctness pairs in the final dataset
    # If rho = 0.5, we want equal efficiency and correctness pairs
    if rho > 0 and all_correctness_pairs:
        target_correctness = int(len(all_efficiency_pairs) * rho / (1 - rho + 1e-8))
        target_correctness = min(target_correctness, len(all_correctness_pairs))
        sampled_correctness = random.sample(all_correctness_pairs, target_correctness)
    else:
        sampled_correctness = []

    all_pairs = all_efficiency_pairs + sampled_correctness
    random.shuffle(all_pairs)

    stats["final_efficiency_pairs"] = len(all_efficiency_pairs)
    stats["final_correctness_pairs"] = len(sampled_correctness)
    stats["total_pairs"] = len(all_pairs)

    return all_pairs, stats


def main():
    parser = argparse.ArgumentParser(description="Build preference pairs")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--traces_dir", type=str, default="data/traces/")
    parser.add_argument("--output", type=str, default="data/pairs/")
    args = parser.parse_args()

    config = load_config(args.config)
    pair_config = config["pairs"]
    set_seed(config["generation"]["seed"])

    traces_dir = Path(args.traces_dir)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Process each dataset
    for dataset_name in config["generation"]["datasets"]:
        trace_file = traces_dir / f"{dataset_name}_traces.jsonl"
        if not trace_file.exists():
            logger.warning(f"Trace file not found: {trace_file}, skipping")
            continue

        logger.info(f"\n{'='*60}")
        logger.info(f"Building pairs for: {dataset_name}")
        logger.info(f"{'='*60}")

        traces_data = load_jsonl(str(trace_file))
        pairs, stats = build_all_pairs(traces_data, pair_config)

        # Save pairs
        output_file = output_dir / f"{dataset_name}_pairs.jsonl"
        save_jsonl(pairs, str(output_file))

        # Print statistics
        logger.info(f"\n--- Pair Construction Statistics ({dataset_name}) ---")
        for key, value in stats.items():
            logger.info(f"  {key}: {value}")

        # Print length distribution of efficiency pairs
        eff_pairs = [p for p in pairs if p["pair_type"] == "efficiency"]
        if eff_pairs:
            chosen_lens = [p["chosen_tokens"] for p in eff_pairs]
            rejected_lens = [p["rejected_tokens"] for p in eff_pairs]
            ratios = [p["length_ratio"] for p in eff_pairs]

            logger.info(f"\n--- Efficiency Pair Length Stats ---")
            logger.info(f"  Chosen (preferred) avg tokens:  {sum(chosen_lens)/len(chosen_lens):.0f}")
            logger.info(f"  Rejected (long) avg tokens:     {sum(rejected_lens)/len(rejected_lens):.0f}")
            logger.info(f"  Avg length ratio:               {sum(ratios)/len(ratios):.2f}x")
            logger.info(f"  Max length ratio:               {max(ratios):.2f}x")

    # Combine all datasets into one training file
    all_pairs = []
    for dataset_name in config["generation"]["datasets"]:
        pair_file = output_dir / f"{dataset_name}_pairs.jsonl"
        if pair_file.exists():
            all_pairs.extend(load_jsonl(str(pair_file)))

    if all_pairs:
        random.shuffle(all_pairs)
        combined_file = output_dir / "train_pairs.jsonl"
        save_jsonl(all_pairs, str(combined_file))
        logger.info(f"\nCombined {len(all_pairs)} pairs saved to {combined_file}")


if __name__ == "__main__":
    main()
