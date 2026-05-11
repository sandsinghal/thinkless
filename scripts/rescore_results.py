"""
Re-score existing evaluation results with updated normalize_answer().

Patches results JSONL files in-place — no GPU needed.

Usage:
    python scripts/rescore_results.py --results_dir results/
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import extract_reasoning_and_answer, check_answer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def rescore_file(results_file: Path):
    """Re-score a results JSONL file with updated answer matching."""
    records = []
    with open(results_file) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        return

    old_correct = sum(1 for r in records if r["is_correct"])
    total = len(records)

    for r in records:
        dataset = r.get("dataset", "gsm8k")
        # Re-extract answer (in case extraction also improved)
        _, extracted = extract_reasoning_and_answer(r["response"], dataset)
        r["extracted_answer"] = extracted
        r["is_correct"] = check_answer(extracted, r["ground_truth"], dataset)

    new_correct = sum(1 for r in records if r["is_correct"])
    recovered = new_correct - old_correct

    logger.info(f"{results_file.name}: {old_correct}/{total} -> {new_correct}/{total} "
                f"(+{recovered} recovered, {new_correct/total:.2%} accuracy)")

    # Write back
    with open(results_file, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    return {"file": results_file.name, "old": old_correct, "new": new_correct, "total": total}


def update_metrics(results_dir: Path):
    """Regenerate metrics JSON files from rescored results."""
    import numpy as np

    # Find all run names
    run_names = set()
    for f in results_dir.glob("*_results.jsonl"):
        # Format: {run_name}_{dataset}_results.jsonl
        parts = f.stem.replace("_results", "").rsplit("_", 1)
        if len(parts) == 2:
            run_names.add(parts[0])

    for run_name in run_names:
        all_metrics = {}
        for dataset_name in ["gsm8k", "math"]:
            results_file = results_dir / f"{run_name}_{dataset_name}_results.jsonl"
            if not results_file.exists():
                continue

            with open(results_file) as f:
                results = [json.loads(l) for l in f if l.strip()]

            correct = sum(1 for r in results if r["is_correct"])
            tokens = [r["num_tokens"] for r in results]

            metrics = {
                "accuracy": correct / len(results) if results else 0,
                "correct": correct,
                "total": len(results),
                "avg_tokens": float(np.mean(tokens)) if tokens else 0,
                "median_tokens": float(np.median(tokens)) if tokens else 0,
                "std_tokens": float(np.std(tokens)) if tokens else 0,
                "min_tokens": min(tokens) if tokens else 0,
                "max_tokens": max(tokens) if tokens else 0,
                "total_tokens": sum(tokens),
                "inference_time_seconds": 0,  # not re-measured
            }

            # Difficulty stratified
            p33 = np.percentile(tokens, 33) if tokens else 0
            p66 = np.percentile(tokens, 66) if tokens else 0
            strata = {"easy": [], "medium": [], "hard": []}
            for r in results:
                if r["num_tokens"] <= p33:
                    strata["easy"].append(r)
                elif r["num_tokens"] <= p66:
                    strata["medium"].append(r)
                else:
                    strata["hard"].append(r)

            diff_analysis = {}
            for level, lr in strata.items():
                if lr:
                    c = sum(1 for r in lr if r["is_correct"])
                    t = [r["num_tokens"] for r in lr]
                    diff_analysis[level] = {
                        "count": len(lr),
                        "accuracy": c / len(lr),
                        "avg_tokens": float(np.mean(t)),
                        "median_tokens": float(np.median(t)),
                    }

            all_metrics[dataset_name] = {
                "metrics": metrics,
                "difficulty_analysis": diff_analysis,
            }

        metrics_file = results_dir / f"{run_name}_metrics.json"
        with open(metrics_file, "w") as f:
            json.dump(all_metrics, f, indent=2, default=str)
        logger.info(f"Updated {metrics_file.name}")


def main():
    parser = argparse.ArgumentParser(description="Re-score results with fixed answer matching")
    parser.add_argument("--results_dir", type=str, default="results/")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    results_files = sorted(results_dir.glob("*_results.jsonl"))

    if not results_files:
        logger.error(f"No results files found in {results_dir}")
        return

    logger.info(f"Re-scoring {len(results_files)} results files...\n")
    for f in results_files:
        rescore_file(f)

    logger.info("\nUpdating metrics files...")
    update_metrics(results_dir)
    logger.info("\nDone! Run 'python -m src.plot_results' to regenerate plots.")


if __name__ == "__main__":
    main()
