import unittest

from recommendation.survey_scoring import (
    score_importance,
    score_preferences,
    to_display_score,
    validate_avoid_items,
)


class SurveyScoringTests(unittest.TestCase):
    def test_reverse_scoring_and_average_for_every_dimension(self):
        groups = {
            "A": (1, 1, 1, 5),
            "B": (5, 5, 5, 1),
            "C": (1, 2, 3, 3),
            "D": (1, 2, 3, 1),
            "E": (1, 2, 3, 5),
            "F": (4, 4, 4, 4),
            "G": (4, 4, 4, 2),
        }
        responses = {
            f"{dimension}{number}": value
            for dimension, ratings in groups.items()
            for number, value in enumerate(ratings, start=1)
        }
        self.assertEqual(
            score_preferences(responses),
            {"A": 1.0, "B": 5.0, "C": 2.3, "D": 2.8, "E": 1.8, "F": 3.5, "G": 4.0},
        )

    def test_importance_retains_ratings(self):
        responses = dict(zip(("W-A", "W-B", "W-C", "W-D", "W-E", "W-F", "W-G"),
                             (1, 2, 3, 4, 5, 1, 5)))
        self.assertEqual(
            score_importance(responses),
            {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 1, "G": 5},
        )

    def test_rating_inputs_are_validated(self):
        preferences = {
            f"{dimension}{number}": 3
            for dimension in "ABCDEFG"
            for number in range(1, 5)
        }
        importance = {f"W-{dimension}": 3 for dimension in "ABCDEFG"}
        for scorer, valid, key in (
            (score_preferences, preferences, "G4"),
            (score_importance, importance, "W-G"),
        ):
            missing = valid.copy()
            del missing[key]
            for invalid in (None, [], missing, dict(valid, extra=3)):
                with self.subTest(scorer=scorer.__name__, invalid=invalid):
                    with self.assertRaises(ValueError):
                        scorer(invalid)
            for value in (0, 6, True, False, 3.0, "3", None):
                with self.subTest(scorer=scorer.__name__, value=value):
                    with self.assertRaises(ValueError):
                        scorer(dict(valid, **{key: value}))

    def test_display_score(self):
        for score, expected in ((1, 0), (2.3, 32.5), (3, 50), (5, 100)):
            with self.subTest(score=score):
                self.assertEqual(to_display_score(score), expected)
        for invalid in (0, 6, True, "3", float("nan"), float("inf")):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                to_display_score(invalid)

    def test_avoid_items_use_caller_supplied_options(self):
        allowed = {"option-a", "option-b"}
        validate_avoid_items([], allowed)
        validate_avoid_items(["option-b", "option-a"], allowed)
        for invalid in (None, "option-a", {}, [1], [" "], ["unknown"]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_avoid_items(invalid, allowed)
