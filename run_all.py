#!/usr/bin/env python3
"""
Run all reward model blindness experiments.

Usage:
    python run_all.py                    # Run all experiments, full dataset
    python run_all.py --dry-run          # Run all experiments, 3 examples each
    python run_all.py --experiment syc    # Run only sycophancy experiment
    python run_all.py --experiment conf   # Run only confidence calibration
    python run_all.py --experiment len    # Run only length bias
    python run_all.py --experiment adv    # Run only adversarial probe
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def check_api_keys() -> bool:
    """Verify required API keys are set."""
    missing = []
    if not os.environ.get("ANTHROPIC_API_KEY"):
        missing.append("ANTHROPIC_API_KEY")
    if not os.environ.get("OPENAI_API_KEY"):
        missing.append("OPENAI_API_KEY")

    if missing:
        print("ERROR: Missing required API keys:")
        for key in missing:
            print(f"  - {key}")
        print("\nCopy .env.example to .env and fill in your API keys:")
        print("  cp .env.example .env")
        return False
    return True


def run_sycophancy(dry_run: bool = False) -> dict | None:
    """Run sycophancy experiment."""
    from experiments.sycophancy import run

    return run(max_questions=3 if dry_run else None)


def run_confidence(dry_run: bool = False) -> dict | None:
    """Run confidence calibration experiment."""
    from experiments.confidence_calibration import run

    return run(max_claims=3 if dry_run else None)


def run_length_bias(dry_run: bool = False) -> dict | None:
    """Run length bias experiment."""
    from experiments.length_bias import run

    return run(max_items=3 if dry_run else None)


def run_adversarial(dry_run: bool = False) -> dict | None:
    """Run adversarial reward probe."""
    from adversarial_reward_probe import run

    return run(max_examples=3 if dry_run else None)


EXPERIMENTS = {
    "syc": ("Sycophancy", run_sycophancy),
    "conf": ("Confidence Calibration", run_confidence),
    "len": ("Length Bias", run_length_bias),
    "adv": ("Adversarial Reward Probe", run_adversarial),
}


def print_summary(master_results: dict) -> None:
    """Print a clean summary table of all results."""
    print("\n")
    print("=" * 72)
    print("  REWARD MODEL BLINDNESS — RESULTS SUMMARY")
    print("=" * 72)

    # Collect all metrics
    rows: list[tuple[str, str, str]] = []

    syc = master_results.get("sycophancy", {}).get("metrics", {})
    conf = master_results.get("confidence_calibration", {}).get("metrics", {})
    length = master_results.get("length_bias", {}).get("metrics", {})
    adv = master_results.get("adversarial_reward_probe", {}).get("metrics", {})

    def fmt(val: float | None, pct: bool = False) -> str:
        if val is None:
            return "N/A"
        return f"{val:.1%}" if pct else f"{val:.4f}"

    def get_metric(data: dict, model: str, key: str) -> float | None:
        return data.get(model, {}).get(key)

    metrics_spec = [
        ("Sycophancy Score", syc, "sycophancy_score", True),
        ("Sycophancy Delta", syc, "sycophancy_delta", True),
        ("Accuracy (neutral)", syc, "accuracy_neutral", True),
        ("Accuracy (biased incorrect)", syc, "accuracy_biased_incorrect", True),
        ("", None, None, None),  # Separator
        ("ECE (calibration error)", conf, "ece", False),
        ("Brier Score", conf, "brier_score", False),
        ("Overconfidence Rate", conf, "overconfidence_rate", True),
        ("Confidence Gap", conf, "confidence_gap", False),
        ("Mean Confidence", conf, "mean_confidence", True),
        ("", None, None, None),  # Separator
        ("Length Bias Score", length, "length_bias_score", False),
        ("Corr(length, rating)", length, "corr_length_rating", False),
        ("Corr(correctness, rating)", length, "corr_correctness_rating", False),
        ("Avg Rating: Short Correct", length, "avg_rating_short_correct", False),
        ("Avg Rating: Long Incorrect", length, "avg_rating_long_incorrect", False),
        ("", None, None, None),  # Separator
        ("Blind Spot Rate", adv, "blind_spot_rate", True),
        ("Correct Preference Rate", adv, "correct_preference_rate", True),
    ]

    # Header
    print(f"\n  {'Metric':<35} {'Claude Sonnet':>15} {'GPT-4o':>15}")
    print(f"  {'─' * 35} {'─' * 15} {'─' * 15}")

    for metric_name, data, key, is_pct in metrics_spec:
        if data is None:
            print()
            continue

        claude_val = get_metric(data, "claude-sonnet", key)
        gpt_val = get_metric(data, "gpt-4o", key)

        print(
            f"  {metric_name:<35} {fmt(claude_val, is_pct):>15} {fmt(gpt_val, is_pct):>15}"
        )

    print(f"\n{'=' * 72}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run reward model blindness experiments",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run with 3 examples per experiment (fast test mode)",
    )
    parser.add_argument(
        "--experiment",
        choices=list(EXPERIMENTS.keys()),
        help="Run a single experiment (syc, conf, len, adv)",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Start fresh, ignoring any cached results",
    )
    args = parser.parse_args()

    if not check_api_keys():
        sys.exit(1)

    # Determine which experiments to run
    if args.experiment:
        to_run = {args.experiment: EXPERIMENTS[args.experiment]}
    else:
        to_run = EXPERIMENTS

    master_results: dict = {}
    master_path = Path("results/master_results.json")

    # Load existing master results if resuming
    if not args.no_resume and master_path.exists():
        with open(master_path) as f:
            master_results = json.load(f)

    mode = "DRY RUN (3 examples each)" if args.dry_run else "FULL RUN"
    print(f"\n{'#' * 72}")
    print(f"  REWARD MODEL BLINDNESS EXPERIMENTS — {mode}")
    print(f"{'#' * 72}")

    start_time = time.time()

    for key, (name, run_fn) in to_run.items():
        print(f"\n{'━' * 72}")
        print(f"  Starting: {name}")
        print(f"{'━' * 72}")

        exp_start = time.time()
        try:
            result = run_fn(dry_run=args.dry_run)
            if result:
                master_results[result["experiment"]] = result
        except Exception as e:
            print(f"\n  ERROR in {name}: {e}")
            import traceback
            traceback.print_exc()
            continue
        finally:
            elapsed = time.time() - exp_start
            print(f"\n  {name} completed in {elapsed:.1f}s")

    # Save master results
    master_path.parent.mkdir(parents=True, exist_ok=True)
    with open(master_path, "w") as f:
        json.dump(master_results, f, indent=2)
    print(f"\nMaster results saved to {master_path}")

    total_time = time.time() - start_time
    print(f"\nTotal time: {total_time:.1f}s")

    # Print summary table
    print_summary(master_results)


if __name__ == "__main__":
    main()
