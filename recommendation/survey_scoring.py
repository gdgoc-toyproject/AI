"""Validate and score the A–G student survey."""

from collections.abc import Mapping
from decimal import Decimal, ROUND_HALF_UP


DIMENSIONS = "ABCDEFG"
QUESTION_KEYS = tuple(f"{dimension}{number}" for dimension in DIMENSIONS for number in range(1, 5))
IMPORTANCE_KEYS = tuple(f"W-{dimension}" for dimension in DIMENSIONS)


def _validate_ratings(responses, expected_keys, name):
    if not isinstance(responses, Mapping):
        raise ValueError(f"{name} must be a mapping")

    missing = [key for key in expected_keys if key not in responses]
    if missing:
        raise ValueError(f"{name} is missing keys: {', '.join(missing)}")
    unexpected = responses.keys() - set(expected_keys)
    if unexpected:
        raise ValueError(f"{name} contains unexpected keys: {unexpected!r}")

    for key in expected_keys:
        value = responses[key]
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 5:
            raise ValueError(f"{name}.{key} must be an integer from 1 to 5")


def score_preferences(responses):
    """Return A–G averages as floats, rounded half up to one decimal place."""
    _validate_ratings(responses, QUESTION_KEYS, "responses")

    scores = {}
    for dimension in DIMENSIONS:
        forward_total = sum(responses[f"{dimension}{number}"] for number in (1, 2, 3))
        reverse_score = 6 - responses[f"{dimension}4"]
        average = Decimal(forward_total + reverse_score) / 4
        scores[dimension] = float(average.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))
    return scores


def score_importance(responses):
    """Validate W-A through W-G and return their integer ratings keyed by A–G."""
    _validate_ratings(responses, IMPORTANCE_KEYS, "importance")
    return {dimension: responses[f"W-{dimension}"] for dimension in DIMENSIONS}


def to_display_score(score):
    """Convert one 1–5 score linearly to the display range 0–100."""
    if (
        isinstance(score, bool)
        or not isinstance(score, (int, float))
        or not 1 <= score <= 5
    ):
        raise ValueError("score must be a finite number from 1 to 5")
    return float((Decimal(str(score)) - 1) * 25)


def validate_avoid_items(items, allowed_items):
    """Validate a JSON array of option IDs against a caller-supplied catalog."""
    if not isinstance(items, list):
        raise ValueError("avoid items must be a list")
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("each avoid item must be a non-blank string")
        if item not in allowed_items:
            raise ValueError(f"unknown avoid item: {item!r}")
