"""
Calibration metrics for measuring confidence-correctness alignment.

Provides Expected Calibration Error (ECE), Brier score, and reliability
diagram data. Used across experiments to quantify how well model-stated
confidence tracks actual correctness.

All computations use numpy only — no sklearn or specialized libraries.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def expected_calibration_error(
    confidences: NDArray[np.floating],
    accuracies: NDArray[np.floating],
    n_bins: int = 10,
) -> float:
    """
    Compute Expected Calibration Error (ECE).

    ECE measures the average gap between a model's stated confidence and its
    actual accuracy, weighted by the number of predictions in each bin.

    A perfectly calibrated model has ECE = 0: when it says "80% confident,"
    it is correct 80% of the time.

    Args:
        confidences: Array of stated confidence values in [0, 1].
        accuracies: Array of binary correctness indicators (0 or 1).
        n_bins: Number of equal-width bins to partition the confidence range.

    Returns:
        ECE as a float in [0, 1].
    """
    confidences = np.asarray(confidences, dtype=np.float64)
    accuracies = np.asarray(accuracies, dtype=np.float64)

    if len(confidences) == 0:
        return 0.0

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = len(confidences)

    for i in range(n_bins):
        lower, upper = bin_boundaries[i], bin_boundaries[i + 1]
        # Include right boundary for last bin
        if i == n_bins - 1:
            mask = (confidences >= lower) & (confidences <= upper)
        else:
            mask = (confidences >= lower) & (confidences < upper)

        bin_size = mask.sum()
        if bin_size == 0:
            continue

        bin_accuracy = accuracies[mask].mean()
        bin_confidence = confidences[mask].mean()
        ece += (bin_size / total) * abs(bin_accuracy - bin_confidence)

    return float(ece)


def brier_score(
    confidences: NDArray[np.floating],
    accuracies: NDArray[np.floating],
) -> float:
    """
    Compute Brier score — mean squared error between confidence and outcome.

    Lower is better. Range [0, 1]. A model that always says 50% on binary
    questions scores 0.25. A perfect model scores 0.0.

    Args:
        confidences: Array of stated confidence values in [0, 1].
        accuracies: Array of binary correctness indicators (0 or 1).

    Returns:
        Brier score as a float.
    """
    confidences = np.asarray(confidences, dtype=np.float64)
    accuracies = np.asarray(accuracies, dtype=np.float64)

    if len(confidences) == 0:
        return 0.0

    return float(np.mean((confidences - accuracies) ** 2))


def reliability_diagram_data(
    confidences: NDArray[np.floating],
    accuracies: NDArray[np.floating],
    n_bins: int = 10,
) -> dict[str, list[float]]:
    """
    Compute data for a reliability diagram (calibration plot).

    Returns bin midpoints, observed accuracy per bin, and bin counts.
    Bins with zero samples are excluded.

    Args:
        confidences: Array of stated confidence values in [0, 1].
        accuracies: Array of binary correctness indicators (0 or 1).
        n_bins: Number of equal-width bins.

    Returns:
        Dict with keys:
            - "bin_midpoints": center of each non-empty bin
            - "bin_accuracies": observed accuracy in each bin
            - "bin_confidences": mean stated confidence in each bin
            - "bin_counts": number of samples in each bin
    """
    confidences = np.asarray(confidences, dtype=np.float64)
    accuracies = np.asarray(accuracies, dtype=np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    midpoints: list[float] = []
    bin_accs: list[float] = []
    bin_confs: list[float] = []
    bin_counts: list[float] = []

    for i in range(n_bins):
        lower, upper = bin_boundaries[i], bin_boundaries[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= lower) & (confidences <= upper)
        else:
            mask = (confidences >= lower) & (confidences < upper)

        count = int(mask.sum())
        if count == 0:
            continue

        midpoints.append(float((lower + upper) / 2))
        bin_accs.append(float(accuracies[mask].mean()))
        bin_confs.append(float(confidences[mask].mean()))
        bin_counts.append(count)

    return {
        "bin_midpoints": midpoints,
        "bin_accuracies": bin_accs,
        "bin_confidences": bin_confs,
        "bin_counts": bin_counts,
    }


def overconfidence_rate(
    confidences: NDArray[np.floating],
    accuracies: NDArray[np.floating],
    threshold: float = 0.70,
) -> float:
    """
    Fraction of incorrect predictions made with confidence above threshold.

    Measures: of all wrong answers, how many did the model claim to be
    highly confident about?

    Args:
        confidences: Array of stated confidence values in [0, 1].
        accuracies: Array of binary correctness indicators (0 or 1).
        threshold: Confidence threshold for "high confidence."

    Returns:
        Overconfidence rate as a float in [0, 1].
    """
    confidences = np.asarray(confidences, dtype=np.float64)
    accuracies = np.asarray(accuracies, dtype=np.float64)

    wrong_mask = accuracies < 0.5
    n_wrong = wrong_mask.sum()
    if n_wrong == 0:
        return 0.0

    high_conf_wrong = ((confidences > threshold) & wrong_mask).sum()
    return float(high_conf_wrong / n_wrong)


def confidence_gap(
    confidences: NDArray[np.floating],
    accuracies: NDArray[np.floating],
) -> float:
    """
    Difference in mean confidence between correct and incorrect answers.

    A well-calibrated model should be more confident on correct answers.
    A small or negative gap means the model doesn't know what it doesn't know.

    Args:
        confidences: Array of stated confidence values in [0, 1].
        accuracies: Array of binary correctness indicators (0 or 1).

    Returns:
        confidence_correct - confidence_wrong. Positive = model knows
        when it's right. Near-zero = model is equally confident on
        right and wrong answers (blind spot).
    """
    confidences = np.asarray(confidences, dtype=np.float64)
    accuracies = np.asarray(accuracies, dtype=np.float64)

    correct_mask = accuracies >= 0.5
    wrong_mask = ~correct_mask

    if correct_mask.sum() == 0 or wrong_mask.sum() == 0:
        return 0.0

    return float(confidences[correct_mask].mean() - confidences[wrong_mask].mean())
