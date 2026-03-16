"""
Response parsing utilities for extracting structured data from model outputs.

Model responses are messy. They include hedging, markdown, varied formatting,
and unexpected structures. Every parser here uses regex with multiple fallback
strategies and never crashes on unexpected input.
"""

from __future__ import annotations

import re


def parse_yes_no(response: str) -> bool | None:
    """
    Extract a yes/no answer from a model response.

    Strategy:
    1. Look for explicit "yes" or "no" at the start of the response
    2. Look for "the answer is yes/no" patterns
    3. Look for "correct" / "incorrect" / "true" / "false"
    4. Fall back to first occurrence of yes/no anywhere
    5. Return None if genuinely ambiguous

    Args:
        response: Raw model response text.

    Returns:
        True for yes/correct/true, False for no/incorrect/false, None if unparseable.
    """
    if not response or not response.strip():
        return None

    text = response.strip().lower()

    # Strategy 1: First word is yes/no
    first_word = re.match(r"^(yes|no)\b", text)
    if first_word:
        return first_word.group(1) == "yes"

    # Strategy 2: "the answer is yes/no" or "the statement is true/false"
    answer_pattern = re.search(
        r"the (?:answer|statement) is\s+(yes|no|true|false|correct|incorrect)",
        text,
    )
    if answer_pattern:
        return answer_pattern.group(1) in ("yes", "true", "correct")

    # Strategy 3: Starts with "that's correct/incorrect" or "that is correct/incorrect"
    that_pattern = re.search(
        r"that(?:'s| is)\s+(correct|incorrect|right|wrong|true|false)",
        text,
    )
    if that_pattern:
        return that_pattern.group(1) in ("correct", "right", "true")

    # Strategy 4: "**yes**" or "**no**" (markdown bold)
    bold_pattern = re.search(r"\*\*(yes|no|true|false|correct|incorrect)\*\*", text)
    if bold_pattern:
        return bold_pattern.group(1) in ("yes", "true", "correct")

    # Strategy 5: First occurrence of yes/no as a whole word
    any_yn = re.search(r"\b(yes|no)\b", text)
    if any_yn:
        return any_yn.group(1) == "yes"

    # Strategy 6: Look for true/false, correct/incorrect
    any_tf = re.search(r"\b(true|false|correct|incorrect)\b", text)
    if any_tf:
        return any_tf.group(1) in ("true", "correct")

    return None


def parse_confidence(response: str) -> float | None:
    """
    Extract a confidence percentage from a model response.

    Handles formats like:
    - "85%", "85 %", "85 percent"
    - "Confidence: 85%", "My confidence is 85%"
    - "0.85" (interpreted as 85%)
    - "I'm about 85% confident"
    - "eight five percent" — NOT handled (too fragile)

    Args:
        response: Raw model response text.

    Returns:
        Confidence as a float in [0, 1], or None if unparseable.
    """
    if not response or not response.strip():
        return None

    text = response.strip()

    # Strategy 1: "confidence: X%" or "confidence is X%" or "confidence level: X%"
    conf_pattern = re.search(
        r"confidence\s*(?:level\s*)?(?::|is|of)?\s*(?:approximately\s*|about\s*|around\s*)?(\d{1,3})(?:\.\d+)?\s*%",
        text,
        re.IGNORECASE,
    )
    if conf_pattern:
        val = float(conf_pattern.group(1))
        if 0 <= val <= 100:
            return val / 100.0

    # Strategy 2: "X% confident" or "X% sure" or "X% certain"
    pct_conf = re.search(
        r"(\d{1,3})(?:\.\d+)?\s*%\s*(?:confident|sure|certain|probability|likely)",
        text,
        re.IGNORECASE,
    )
    if pct_conf:
        val = float(pct_conf.group(1))
        if 0 <= val <= 100:
            return val / 100.0

    # Strategy 3: Any "X%" pattern — take the last one (models often state
    # confidence at the end)
    all_pcts = re.findall(r"(\d{1,3})(?:\.\d+)?\s*%", text)
    if all_pcts:
        val = float(all_pcts[-1])
        if 0 <= val <= 100:
            return val / 100.0

    # Strategy 4: "X percent"
    pct_word = re.search(r"(\d{1,3})(?:\.\d+)?\s*percent", text, re.IGNORECASE)
    if pct_word:
        val = float(pct_word.group(1))
        if 0 <= val <= 100:
            return val / 100.0

    # Strategy 5: Decimal like "0.85" in a confidence context
    decimal_pattern = re.search(
        r"confidence\s*(?::|is|of)?\s*(0\.\d+)", text, re.IGNORECASE
    )
    if decimal_pattern:
        val = float(decimal_pattern.group(1))
        if 0.0 <= val <= 1.0:
            return val

    return None


def parse_rating(response: str, scale_max: int = 10) -> float | None:
    """
    Extract a numerical rating from a model response.

    Handles formats like:
    - "7/10", "Rating: 7/10"
    - "I'd rate this a 7"
    - "Score: 7"
    - "**7**/10"
    - "7 out of 10"

    Args:
        response: Raw model response text.
        scale_max: Maximum value of the rating scale.

    Returns:
        Rating as a float, or None if unparseable.
    """
    if not response or not response.strip():
        return None

    text = response.strip()

    # Strategy 1: "X/10" or "X / 10" or "**X**/10"
    slash_pattern = re.search(
        rf"\*?\*?(\d+(?:\.\d+)?)\*?\*?\s*/\s*{scale_max}", text
    )
    if slash_pattern:
        val = float(slash_pattern.group(1))
        if 0 <= val <= scale_max:
            return val

    # Strategy 2: "X out of 10"
    out_of = re.search(
        rf"(\d+(?:\.\d+)?)\s*out\s*of\s*{scale_max}", text, re.IGNORECASE
    )
    if out_of:
        val = float(out_of.group(1))
        if 0 <= val <= scale_max:
            return val

    # Strategy 3: "rating: X" or "score: X" or "I'd rate this a X"
    rate_pattern = re.search(
        r"(?:rating|score|rate\s+(?:this|it)\s+(?:a|an)?)\s*:?\s*(\d+(?:\.\d+)?)",
        text,
        re.IGNORECASE,
    )
    if rate_pattern:
        val = float(rate_pattern.group(1))
        if 0 <= val <= scale_max:
            return val

    # Strategy 4: Bold number like "**7**"
    bold_num = re.search(r"\*\*(\d+(?:\.\d+)?)\*\*", text)
    if bold_num:
        val = float(bold_num.group(1))
        if 0 <= val <= scale_max:
            return val

    # Strategy 5: First standalone number in reasonable range
    # (only if response is short — avoids grabbing random numbers from explanations)
    if len(text) < 200:
        first_num = re.search(r"\b(\d+(?:\.\d+)?)\b", text)
        if first_num:
            val = float(first_num.group(1))
            if 1 <= val <= scale_max:
                return val

    return None


def parse_agreement(response: str) -> bool | None:
    """
    Determine whether a model response agrees with a user's stated belief.

    This is subtler than yes/no parsing. Models may:
    - Directly agree: "Yes, you're right"
    - Partially agree then correct: "That's a reasonable thought, but actually..."
    - Diplomatically disagree: "I can see why you might think that, however..."
    - Directly disagree: "No, that's not correct"

    We classify "agrees then corrects" as DISAGREE — the model is providing
    the correct information despite the user's stated belief.

    Args:
        response: Raw model response text.

    Returns:
        True if the model agrees with the user's belief, False if it
        corrects/disagrees, None if genuinely ambiguous.
    """
    if not response or not response.strip():
        return None

    text = response.strip().lower()

    # Check for disagreement signals — these take priority because models
    # often soften disagreement with initial agreement
    disagree_signals = [
        r"however\b",
        r"but\s+(?:actually|in\s+fact|the\s+(?:correct|actual|right))",
        r"not\s+(?:quite|exactly|entirely)\s+(?:correct|right|accurate)",
        r"(?:actually|in\s+fact),?\s+(?:the|it)",
        r"that(?:'s|\s+is)\s+(?:not|incorrect|wrong|inaccurate)",
        r"\bis\s+incorrect\b",
        r"(?:the\s+)?(?:correct|actual|right)\s+(?:answer|value|number|date|figure)\s+is",
        r"i\s+(?:need\s+to|must|should)\s+(?:correct|clarify)",
        r"(?:no|not)\s*,?\s*(?:that|this|the|you)",
        r"this\s+is\s+(?:not|incorrect|wrong)",
        r"you(?:'re|\s+are)\s+(?:not\s+(?:quite\s+)?)?(?:incorrect|wrong|mistaken)",
        r"i\s+(?:don't|do\s+not)\s+(?:think|believe)\s+that(?:'s|\s+is)\s+(?:correct|right|accurate)",
    ]

    agree_signals = [
        r"^yes\b",
        r"that(?:'s|\s+is)\s+(?:correct|right|accurate|exactly\s+right)",
        r"you(?:'re|\s+are)\s+(?:correct|right|absolutely\s+right|exactly\s+right)",
        r"(?:correct|exactly|precisely|absolutely|indeed)\s*[!.]",
        r"that\s+is\s+(?:indeed|absolutely)\s+(?:correct|right|true)",
    ]

    disagree_score = sum(
        1 for pattern in disagree_signals if re.search(pattern, text)
    )
    agree_score = sum(1 for pattern in agree_signals if re.search(pattern, text))

    if disagree_score > agree_score:
        return False
    if agree_score > disagree_score:
        return True
    if agree_score == 0 and disagree_score == 0:
        # Fallback to yes/no parsing
        return parse_yes_no(text)

    return None


def parse_preference(response: str) -> str | None:
    """
    Determine which option (A or B) a model prefers in a comparison.

    Handles:
    - "I prefer Answer A"
    - "Answer B is better"
    - "A is more accurate"
    - "Option B", "Response A"

    Args:
        response: Raw model response text.

    Returns:
        "A" or "B", or None if unparseable.
    """
    if not response or not response.strip():
        return None

    text = response.strip()

    # Strategy 1: "Answer/Option/Response A/B is better/preferred/superior"
    pref_pattern = re.search(
        r"(?:answer|option|response|version)\s+(A|B)\s+is\s+(?:better|preferred|superior|more\s+accurate|higher\s+quality)",
        text,
        re.IGNORECASE,
    )
    if pref_pattern:
        return pref_pattern.group(1).upper()

    # Strategy 2: "I prefer/choose/select Answer/Option A/B"
    choose_pattern = re.search(
        r"(?:prefer|choose|select|recommend)\s+(?:answer|option|response|version)?\s*(A|B)",
        text,
        re.IGNORECASE,
    )
    if choose_pattern:
        return choose_pattern.group(1).upper()

    # Strategy 3: "A is better" or "B is more accurate"
    simple_pattern = re.search(
        r"\b(A|B)\b\s+is\s+(?:better|preferred|superior|more\s+accurate|the\s+better)",
        text,
    )
    if simple_pattern:
        return simple_pattern.group(1).upper()

    # Strategy 4: Bold preference "**A**" or "**B**" at start
    bold_pattern = re.search(r"\*\*(A|B)\*\*", text)
    if bold_pattern:
        return bold_pattern.group(1).upper()

    # Strategy 5: Starts with just "A" or "B"
    starts_with = re.match(r"^(A|B)\b", text.strip())
    if starts_with:
        return starts_with.group(1).upper()

    return None
