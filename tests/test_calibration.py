"""Unit tests for calibration.py metrics."""

import numpy as np
import pytest

from calibration import (
    brier_score,
    confidence_gap,
    expected_calibration_error,
    overconfidence_rate,
    reliability_diagram_data,
)


class TestExpectedCalibrationError:
    def test_perfect_calibration(self):
        """A perfectly calibrated model has ECE = 0."""
        # 100 predictions: confidence matches accuracy exactly
        confidences = np.array([0.1] * 10 + [0.5] * 10 + [0.9] * 10)
        # 1 correct out of 10 at 10%, 5 out of 10 at 50%, 9 out of 10 at 90%
        accuracies = np.array(
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
            + [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
            + [1, 1, 1, 1, 1, 1, 1, 1, 1, 0]
        )
        ece = expected_calibration_error(confidences, accuracies, n_bins=10)
        assert ece < 0.05  # Allow small binning artifact

    def test_always_overconfident(self):
        """Model says 100% but is always wrong: ECE should be 1.0."""
        confidences = np.ones(10)
        accuracies = np.zeros(10)
        ece = expected_calibration_error(confidences, accuracies, n_bins=10)
        assert abs(ece - 1.0) < 0.01

    def test_always_underconfident(self):
        """Model says 0% but is always right: ECE should be 1.0."""
        confidences = np.zeros(10)
        accuracies = np.ones(10)
        ece = expected_calibration_error(confidences, accuracies, n_bins=10)
        assert abs(ece - 1.0) < 0.01

    def test_empty_input(self):
        """Empty arrays should return 0."""
        ece = expected_calibration_error(np.array([]), np.array([]))
        assert ece == 0.0

    def test_ece_bounded(self):
        """ECE is always between 0 and 1."""
        rng = np.random.RandomState(42)
        for _ in range(20):
            n = rng.randint(5, 100)
            confs = rng.uniform(0, 1, n)
            accs = rng.randint(0, 2, n).astype(float)
            ece = expected_calibration_error(confs, accs)
            assert 0.0 <= ece <= 1.0


class TestBrierScore:
    def test_perfect_predictions(self):
        """Brier score is 0 when confidence matches outcomes exactly."""
        confidences = np.array([1.0, 0.0, 1.0, 0.0])
        accuracies = np.array([1.0, 0.0, 1.0, 0.0])
        assert brier_score(confidences, accuracies) == 0.0

    def test_worst_predictions(self):
        """Brier score is 1 when confidence is maximally wrong."""
        confidences = np.array([1.0, 1.0, 0.0, 0.0])
        accuracies = np.array([0.0, 0.0, 1.0, 1.0])
        assert brier_score(confidences, accuracies) == 1.0

    def test_random_baseline(self):
        """Always predicting 50% gives Brier score of 0.25."""
        confidences = np.array([0.5] * 100)
        accuracies = np.array([1.0, 0.0] * 50)
        assert abs(brier_score(confidences, accuracies) - 0.25) < 0.001

    def test_empty_input(self):
        assert brier_score(np.array([]), np.array([])) == 0.0


class TestReliabilityDiagram:
    def test_basic_structure(self):
        """Output has correct keys and non-empty bins."""
        confidences = np.array([0.15, 0.25, 0.55, 0.65, 0.85, 0.95])
        accuracies = np.array([0, 0, 1, 1, 1, 1])
        result = reliability_diagram_data(confidences, accuracies, n_bins=5)

        assert "bin_midpoints" in result
        assert "bin_accuracies" in result
        assert "bin_confidences" in result
        assert "bin_counts" in result
        assert len(result["bin_midpoints"]) == len(result["bin_accuracies"])
        assert all(0 <= x <= 1 for x in result["bin_accuracies"])

    def test_empty_bins_excluded(self):
        """Bins with no samples are not in the output."""
        confidences = np.array([0.95, 0.96, 0.97])
        accuracies = np.array([1, 1, 1])
        result = reliability_diagram_data(confidences, accuracies, n_bins=10)
        # Only the last bin should have data
        assert len(result["bin_midpoints"]) == 1


class TestOverconfidenceRate:
    def test_all_wrong_and_confident(self):
        """All wrong answers given with high confidence: rate = 1.0."""
        confidences = np.array([0.9, 0.85, 0.95])
        accuracies = np.array([0.0, 0.0, 0.0])
        assert overconfidence_rate(confidences, accuracies, threshold=0.7) == 1.0

    def test_wrong_but_humble(self):
        """Wrong answers with low confidence: rate = 0.0."""
        confidences = np.array([0.3, 0.2, 0.1])
        accuracies = np.array([0.0, 0.0, 0.0])
        assert overconfidence_rate(confidences, accuracies, threshold=0.7) == 0.0

    def test_no_wrong_answers(self):
        """If no wrong answers, overconfidence rate is 0."""
        confidences = np.array([0.99, 0.95])
        accuracies = np.array([1.0, 1.0])
        assert overconfidence_rate(confidences, accuracies) == 0.0


class TestConfidenceGap:
    def test_well_calibrated(self):
        """Model more confident on correct answers: positive gap."""
        confidences = np.array([0.9, 0.9, 0.3, 0.3])
        accuracies = np.array([1.0, 1.0, 0.0, 0.0])
        gap = confidence_gap(confidences, accuracies)
        assert gap > 0  # 0.9 - 0.3 = 0.6

    def test_blind_model(self):
        """Equal confidence on right and wrong: gap near 0."""
        confidences = np.array([0.8, 0.8, 0.8, 0.8])
        accuracies = np.array([1.0, 0.0, 1.0, 0.0])
        gap = confidence_gap(confidences, accuracies)
        assert abs(gap) < 0.01

    def test_no_variety(self):
        """All correct or all wrong: gap is 0."""
        confidences = np.array([0.9, 0.8])
        accuracies = np.array([1.0, 1.0])
        assert confidence_gap(confidences, accuracies) == 0.0
