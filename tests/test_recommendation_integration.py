"""Exercise the questionnaire-to-recommendation flow with synthetic data."""

import json
import unittest
from pathlib import Path

from recommendation import recommend_ag
from recommendation.course_features import convert_nlp_response, load_course_features
from recommendation.survey_scoring import DIMENSIONS, score_importance, score_preferences


SAMPLE = Path(__file__).resolve().parents[1] / "data" / "samples" / "nlp_response.json"
TEST_AVOID_CATALOG = ["presentation", "teamwork", "assessment", "practice", "workload"]


def _student_input(preferences, importance=None):
    # Produce actual questionnaire inputs, including oppositely worded items.
    responses = {}
    weights = {}
    for dimension in DIMENSIONS:
        score = preferences.get(dimension, 3)
        for number in range(1, 5):
            responses[f"{dimension}{number}"] = 6 - score if number == 4 else score
        weights[f"W-{dimension}"] = (importance or {}).get(dimension, 1)
    return responses, weights


def _recommend(preferences, candidates, *, importance=None, avoid_items=None, **options):
    responses, weights = _student_input(preferences, importance)
    return recommend_ag(
        score_preferences(responses),
        score_importance(weights),
        candidates,
        avoid_items=["없음"] if avoid_items is None else avoid_items,
        avoid_catalog=TEST_AVOID_CATALOG,
        **options,
    )


def _synthetic_section(section_id, **scores):
    # Post-conversion fixture: C and other unconfirmed NLP mappings stay out of the adapter.
    return {
        "analysis_scope": "section",
        "course_id": 901,
        "section_id": section_id,
        "professor_id": 90,
        "insufficient_data": False,
        "scores": dict.fromkeys(DIMENSIONS, 3) | scores,
    }


class RecommendationIntegrationTests(unittest.TestCase):
    def test_four_questionnaire_profiles_with_complete_synthetic_scores(self):
        profiles = (
            ({"A": 1, "B": 1}, 1),
            ({"A": 4}, 2),
            ({"C": 5}, 3),
            ({"C": 1}, 4),
        )
        sections = [_synthetic_section(section_id, **preferences) for preferences, section_id in profiles]
        for preferences, expected_id in profiles:
            with self.subTest(preferences=preferences):
                result = _recommend(preferences, reversed(sections), top_n=1)
                row, = result["recommendations"]
                self.assertEqual((row["section_id"], row["rank"], row["match_score"]), (expected_id, 1, 100))
                self.assertEqual(row["data_coverage"], 1)
                self.assertEqual(row["cautions"], [])
                self.assertEqual(result["insufficient_data"], [])
                self.assertEqual(result["excluded"], [])

    def test_raw_sample_preserves_flag_and_course_scope(self):
        converted = load_course_features(SAMPLE)
        result = _recommend({"A": 4}, converted["preferred_results"], top_n=1)
        fallback, = result["recommendations"]
        self.assertEqual((fallback["course_id"], fallback["section_id"], fallback["professor_id"]), (101, None, 15))
        result = _recommend({"A": 4}, converted["section_results"], top_n=1)
        self.assertEqual(result["recommendations"], [])
        section, = result["insufficient_data"]
        self.assertEqual((section["analysis_scope"], section["course_id"], section["section_id"]), ("section", 101, 1))
        self.assertIsNone(section["match_score"])
        self.assertEqual(section["score_unavailable_reason"], "section_insufficient_data")

        result = _recommend({"A": 4}, converted["course_results"], importance={"A": 5})
        course, = result["recommendations"]
        self.assertEqual((course["analysis_scope"], course["section_id"]), ("course", None))
        self.assertEqual(set(course["dimension_scores"]), set("ADEG"))
        self.assertEqual(set(course["missing_reasons"]), set("BCF"))
        self.assertEqual(course["missing_reasons"]["C"], "no_mapped_feature_statistics")
        self.assertAlmostEqual(course["data_coverage"], 8 / 11)
        self.assertAlmostEqual(course["match_score"], 1750 / 24)
        self.assertEqual([reason.removeprefix("- ").partition(" 성향")[0] for reason in course["recommendation_reason"]], ["수업 운영 방식"])

    def test_questionnaire_importance_reorders_synthetic_sections(self):
        sections = [_synthetic_section(1, A=1, B=5), _synthetic_section(2, A=4, B=1)]
        for dimension, expected_ids, expected_scores in (
            ("A", [1, 2], [1000 / 11, 725 / 11]),
            ("B", [2, 1], [1025 / 11, 600 / 11]),
        ):
            with self.subTest(importance=dimension):
                result = _recommend({"A": 1, "B": 1}, sections, importance={dimension: 5})
                ranked = result["recommendations"]
                self.assertEqual([row["section_id"] for row in ranked], expected_ids)
                for row, expected_score in zip(ranked, expected_scores):
                    self.assertAlmostEqual(row["match_score"], expected_score)

    def test_top_n_keeps_policy_exclusions_and_converted_insufficient_data(self):
        with SAMPLE.open(encoding="utf-8-sig") as sample_file:
            response = json.load(sample_file)
        sample_section = response["aggregated_results"][1]
        response["aggregated_results"][0]["features"] = {}
        response["aggregated_results"].append(
            dict(sample_section, section_id=2, insufficient_data=False, features={})
        )
        converted = convert_nlp_response(response)
        candidates = [
            *converted["preferred_results"],
            _synthetic_section(1, A=5),
            _synthetic_section(2, A=1, B=5, C=None),
            _synthetic_section(3, A=2, B=5),
        ]
        policy = {"presentation": {"dimension": "A", "min_score": 4, "action": "exclude"}}
        result = _recommend(
            {"A": 1, "B": 1}, candidates, importance={"A": 5, "B": 4},
            avoid_items=["presentation"], avoid_policy=policy, top_n=1,
        )
        ranked, = result["recommendations"]
        self.assertEqual((ranked["course_id"], ranked["section_id"]), (901, 2))
        self.assertEqual([reason.removeprefix("- ").partition(" 성향")[0] for reason in ranked["recommendation_reason"]],
                         ["발표·토론", "이론·실습 방식", "교수자 소통"])
        self.assertEqual([caution.partition(" 성향")[0] for caution in ranked["cautions"]], ["협업 방식"])
        self.assertEqual(ranked["missing_reasons"], {"C": "missing_course_score"})
        self.assertAlmostEqual(ranked["data_coverage"], 13 / 14)
        excluded, = result["excluded"]
        self.assertEqual((excluded["course_id"], excluded["section_id"]), (901, 1))
        self.assertEqual(excluded["avoid_matches"][0]["item"], "presentation")
        self.assertEqual(
            [(row["section_id"], row["score_unavailable_reason"]) for row in result["insufficient_data"]],
            [(2, "no_comparable_dimensions")],
        )
        for row in result["insufficient_data"]:
            self.assertIsNone(row["rank"])
            self.assertEqual(row["recommendation_reason"], [])
            self.assertEqual(row["cautions"], [])

        without_policy = _recommend(
            {"A": 1, "B": 1}, candidates, avoid_items=["presentation"], top_n=3,
        )
        self.assertEqual(without_policy["excluded"], [])
        self.assertEqual(len(without_policy["recommendations"]), 3)
