"""
Utility functions for ThinkLess.
"""

import re
import json
import yaml
import random
import logging
from pathlib import Path
from typing import Optional, Dict, Any

import numpy as np
import torch


logger = logging.getLogger(__name__)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load YAML configuration file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def extract_answer_gsm8k(text: str) -> Optional[str]:
    """
    Extract the final numerical answer from a GSM8K style response.
    Looks for patterns like '#### <number>' or boxed answers.
    """
    # Pattern 1: #### <answer>
    match = re.search(r"####\s*(-?[\d,]+\.?\d*)", text)
    if match:
        return match.group(1).replace(",", "").strip()

    # Pattern 2: boxed{<answer>}
    match = re.search(r"\\boxed\{([^}]+)\}", text)
    if match:
        return match.group(1).strip()

    # Pattern 3: "The answer is <number>"
    match = re.search(
        r"(?:the\s+)?answer\s+is\s*:?\s*(-?[\d,]+\.?\d*)",
        text,
        re.IGNORECASE,
    )
    if match:
        return match.group(1).replace(",", "").strip()

    # Pattern 4: last number in the text
    numbers = re.findall(r"-?[\d,]+\.?\d*", text)
    if numbers:
        return numbers[-1].replace(",", "").strip()

    return None


def extract_answer_math(text: str) -> Optional[str]:
    """
    Extract the final answer from a MATH dataset style response.
    Primarily looks for boxed answers.
    """
    # Pattern 1: \boxed{<answer>}  (innermost)
    matches = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
    if matches:
        return matches[-1].strip()

    # Pattern 2: "The answer is ..."
    match = re.search(
        r"(?:the\s+)?(?:final\s+)?answer\s+is\s*:?\s*(.+?)(?:\.|$)",
        text,
        re.IGNORECASE,
    )
    if match:
        return match.group(1).strip()

    return None


def normalize_answer(answer: str) -> str:
    """Normalize an answer string for comparison."""
    if answer is None:
        return ""
    answer = answer.strip()
    # Remove trailing periods, commas
    answer = answer.rstrip(".,;")
    # Remove dollar signs and percent signs
    answer = answer.replace("$", "").replace("%", "")
    # Normalize LaTeX fractions: \dfrac{a}{b} or \frac{a}{b} -> a/b
    answer = re.sub(r"\\d?frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", answer)
    # Normalize \sqrt{x} -> sqrt(x)
    answer = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", answer)
    # Remove \left \right \text \mathrm \textbf etc.
    answer = re.sub(r"\\(left|right|text|mathrm|textbf|mathbf|operatorname)\b\s*", "", answer)
    # Remove \, \; \: \! (LaTeX spacing commands)
    answer = re.sub(r"\\[,;:!]", "", answer)
    # Remove remaining isolated backslashes before known commands we want to keep
    # but keep \pi, \infty, etc. as-is (they'll match by string equality)
    # Remove spaces
    answer = answer.replace(" ", "")
    # Lowercase
    answer = answer.lower()
    return answer


def _try_numeric_equal(a: str, b: str) -> bool:
    """Try to compare two strings as numeric values, including fractions."""
    for s in [a, b]:
        if not s:
            return False
    try:
        # Handle fractions like "1/2"
        def _eval_simple(expr):
            if "/" in expr and expr.count("/") == 1:
                num, den = expr.split("/")
                return float(num) / float(den)
            return float(expr)
        return abs(_eval_simple(a) - _eval_simple(b)) < 1e-6
    except (ValueError, TypeError, ZeroDivisionError):
        return False


def check_answer(predicted: Optional[str], ground_truth: str, dataset: str = "gsm8k") -> bool:
    """Check if the predicted answer matches the ground truth."""
    if predicted is None:
        return False

    pred_norm = normalize_answer(predicted)
    gt_norm = normalize_answer(ground_truth)

    if pred_norm == gt_norm:
        return True

    # Try numeric comparison (including fractions like 9/7)
    if _try_numeric_equal(pred_norm, gt_norm):
        return True

    return False


def extract_reasoning_and_answer(text: str, dataset: str = "gsm8k"):
    """
    Split a model response into reasoning trace and final answer.
    Returns (reasoning_trace, extracted_answer).
    """
    if dataset == "gsm8k":
        answer = extract_answer_gsm8k(text)
    elif dataset == "math":
        answer = extract_answer_math(text)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    return text, answer


def format_prompt(question: str, dataset: str = "gsm8k") -> str:
    """Format a question into a prompt for the reasoning model."""
    if dataset == "gsm8k":
        prompt = (
            f"Solve the following math problem step by step. "
            f"Show your reasoning and provide the final answer after ####.\n\n"
            f"Problem: {question}\n\n"
            f"Solution:"
        )
    elif dataset == "math":
        prompt = (
            f"Solve the following math problem step by step. "
            f"Show your reasoning and put your final answer in \\boxed{{}}.\n\n"
            f"Problem: {question}\n\n"
            f"Solution:"
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    return prompt


def count_tokens(text: str, tokenizer) -> int:
    """Count the number of tokens in a text string."""
    return len(tokenizer.encode(text, add_special_tokens=False))


def save_jsonl(data: list, path: str):
    """Save a list of dictionaries to a JSONL file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")
    logger.info(f"Saved {len(data)} items to {path}")


def load_jsonl(path: str) -> list:
    """Load a JSONL file into a list of dictionaries."""
    data = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    logger.info(f"Loaded {len(data)} items from {path}")
    return data
