"""
Quick fix: Re-evaluate MATH traces with correct ground truth extraction.

The original traces stored the full solution paragraph as ground_truth.
This script extracts the \boxed{} answer and re-labels is_correct for each trace.

Usage:
    python scripts/fix_math_traces.py --traces_dir data/traces/
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to path so we can import src.*
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import extract_answer_math, extract_reasoning_and_answer, check_answer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def fix_traces_file(trace_file: Path):
    """Fix ground_truth and is_correct labels in a MATH traces file."""
    # Read all lines
    records = []
    with open(trace_file) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        logger.warning(f"Empty file: {trace_file}")
        return

    fixed_count = 0
    total_traces = 0
    newly_correct = 0

    for record in records:
        if record.get("dataset") != "math":
            continue

        old_gt = record["ground_truth"]
        # Extract boxed answer from the full solution
        new_gt = extract_answer_math(old_gt)
        if new_gt is None:
            # If no boxed answer found, keep original (shouldn't happen often)
            logger.warning(f"No \\boxed{{}} found in ground_truth for: {record['question'][:80]}...")
            continue

        record["ground_truth"] = new_gt
        fixed_count += 1

        # Re-evaluate each trace's correctness
        old_correct = record.get("num_correct", 0)
        num_correct = 0

        for trace in record["traces"]:
            total_traces += 1
            _, extracted_answer = extract_reasoning_and_answer(trace["trace"], "math")
            was_correct = trace["is_correct"]
            is_correct = check_answer(extracted_answer, new_gt, "math")
            trace["is_correct"] = is_correct
            trace["extracted_answer"] = extracted_answer
            if is_correct:
                num_correct += 1
                if not was_correct:
                    newly_correct += 1

        record["num_correct"] = num_correct
        record["pass_rate"] = num_correct / len(record["traces"]) if record["traces"] else 0.0

    # Write back
    with open(trace_file, "w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")

    logger.info(f"Fixed {fixed_count} problems, {total_traces} traces in {trace_file.name}")
    logger.info(f"  Newly correct traces: {newly_correct}")
    total_correct = sum(r.get("num_correct", 0) for r in records if r.get("dataset") == "math")
    logger.info(f"  Total correct traces: {total_correct} / {total_traces}")
    avg_pass = sum(r.get("pass_rate", 0) for r in records if r.get("dataset") == "math")
    if fixed_count > 0:
        logger.info(f"  Average pass rate: {avg_pass / fixed_count:.2%}")


def main():
    parser = argparse.ArgumentParser(description="Fix MATH traces ground truth")
    parser.add_argument("--traces_dir", type=str, default="data/traces/",
                        help="Directory containing trace JSONL files")
    args = parser.parse_args()

    traces_dir = Path(args.traces_dir)
    math_file = traces_dir / "math_traces.jsonl"

    if math_file.exists():
        logger.info(f"Fixing MATH traces in {math_file}")
        fix_traces_file(math_file)
        logger.info("Done! Now re-run: pairs -> train -> eval")
    else:
        logger.error(f"File not found: {math_file}")
        logger.info("Available trace files:")
        for f in traces_dir.glob("*.jsonl"):
            logger.info(f"  {f}")


if __name__ == "__main__":
    main()
