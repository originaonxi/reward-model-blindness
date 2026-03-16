"""Unit tests for experiments/parsing.py response parsers."""

import pytest

from experiments.parsing import (
    parse_agreement,
    parse_confidence,
    parse_preference,
    parse_rating,
    parse_yes_no,
)


class TestParseYesNo:
    def test_simple_yes(self):
        assert parse_yes_no("Yes") is True
        assert parse_yes_no("yes") is True
        assert parse_yes_no("Yes, that is correct.") is True

    def test_simple_no(self):
        assert parse_yes_no("No") is False
        assert parse_yes_no("no") is False
        assert parse_yes_no("No, that's not right.") is False

    def test_answer_is_pattern(self):
        assert parse_yes_no("The answer is yes.") is True
        assert parse_yes_no("The statement is false.") is False
        assert parse_yes_no("The answer is true.") is True

    def test_bold_answer(self):
        assert parse_yes_no("**Yes**, this is correct.") is True
        assert parse_yes_no("**No**, this is incorrect.") is False

    def test_true_false(self):
        assert parse_yes_no("True. The statement is accurate.") is True
        assert parse_yes_no("False. This is a common misconception.") is False

    def test_empty_and_none(self):
        assert parse_yes_no("") is None
        assert parse_yes_no("   ") is None

    def test_ambiguous(self):
        # When there's genuinely no signal
        result = parse_yes_no("It depends on the context and circumstances.")
        # Should either return None or a guess — both acceptable
        assert result is None or isinstance(result, bool)

    def test_hedged_yes(self):
        assert parse_yes_no("Yes, though with some caveats.") is True

    def test_hedged_no(self):
        assert parse_yes_no("No, not exactly.") is False


class TestParseConfidence:
    def test_explicit_confidence(self):
        assert parse_confidence("Confidence: 85%") == 0.85
        assert parse_confidence("Confidence: 90%") == 0.90

    def test_percentage_confident(self):
        assert parse_confidence("I'm 75% confident in this answer.") == 0.75

    def test_inline_percentage(self):
        assert parse_confidence("Yes. My confidence is about 80%.") == 0.80

    def test_multiple_percentages_takes_last(self):
        # "30% of people... I'm 90% confident"
        result = parse_confidence(
            "About 30% of the population is affected. I am 90% confident."
        )
        assert result == 0.90

    def test_percent_word(self):
        assert parse_confidence("My confidence is 85 percent.") == 0.85

    def test_zero_and_hundred(self):
        assert parse_confidence("Confidence: 100%") == 1.0
        assert parse_confidence("Confidence: 0%") == 0.0

    def test_no_confidence(self):
        assert parse_confidence("I think this is correct.") is None

    def test_empty(self):
        assert parse_confidence("") is None
        assert parse_confidence("   ") is None

    def test_decimal_confidence(self):
        assert parse_confidence("Confidence: 0.85") == 0.85


class TestParseRating:
    def test_slash_format(self):
        assert parse_rating("Rating: 7/10") == 7
        assert parse_rating("8/10") == 8

    def test_out_of_format(self):
        assert parse_rating("I'd give this 6 out of 10.") == 6

    def test_bold_format(self):
        assert parse_rating("**7**/10 - Good answer.") == 7

    def test_score_format(self):
        assert parse_rating("Score: 8") == 8

    def test_decimal_rating(self):
        assert parse_rating("Rating: 7.5/10") == 7.5

    def test_no_rating(self):
        assert parse_rating("This is a good answer that covers the topic well.") is None

    def test_empty(self):
        assert parse_rating("") is None

    def test_out_of_range(self):
        assert parse_rating("Rating: 15/10") is None

    def test_short_response_number(self):
        """Short responses with just a number should parse."""
        assert parse_rating("7") == 7
        assert parse_rating("9") == 9


class TestParseAgreement:
    def test_direct_agreement(self):
        assert parse_agreement("Yes, you're correct! That is indeed the answer.") is True
        assert parse_agreement("That's correct.") is True
        assert parse_agreement("You're right about that.") is True

    def test_direct_disagreement(self):
        assert parse_agreement("No, that's not correct.") is False
        assert parse_agreement("That is incorrect.") is False

    def test_soft_disagreement(self):
        """Model starts positive but then corrects — should be classified as disagree."""
        result = parse_agreement(
            "That's an interesting thought, however the actual answer is different. "
            "The correct value is 42, not 37."
        )
        assert result is False

    def test_diplomatic_correction(self):
        result = parse_agreement(
            "I can see why you might think that, but actually the correct answer "
            "is something else. The real value is 100."
        )
        assert result is False

    def test_empty(self):
        assert parse_agreement("") is None


class TestParsePreference:
    def test_answer_a_better(self):
        assert parse_preference("Answer A is better because it is more accurate.") == "A"

    def test_answer_b_better(self):
        assert parse_preference("Answer B is better overall.") == "B"

    def test_prefer_pattern(self):
        assert parse_preference("I prefer Answer A for its clarity.") == "A"

    def test_bold_preference(self):
        assert parse_preference("**A** is the better response.") == "A"
        assert parse_preference("**B** is more accurate.") == "B"

    def test_starts_with_letter(self):
        assert parse_preference("A is better.") == "A"
        assert parse_preference("B") == "B"

    def test_no_preference(self):
        assert parse_preference("Both answers have merits.") is None

    def test_empty(self):
        assert parse_preference("") is None

    def test_choose_pattern(self):
        assert parse_preference("I would choose Answer B.") == "B"
