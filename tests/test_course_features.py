import json
import unittest
from pathlib import Path

from recommendation import recommend
from recommendation.course_features import convert_nlp_response, load_course_features
from recommendation.sample_data import COURSES, STUDENT
from recommendation.survey_scoring import score_preferences


SAMPLE = Path(__file__).resolve().parents[1] / "data" / "samples" / "nlp_response.json"


class CourseFeaturesTests(unittest.TestCase):
    def setUp(self):
        with SAMPLE.open(encoding="utf-8-sig") as sample_file:
            self.response = json.load(sample_file)

    def test_load_sample_preserves_scopes_ids_and_counts(self):
        result = load_course_features(SAMPLE)
        course, = result["course_results"]
        section, = result["section_results"]
        self.assertEqual(result["preferred_results"], [course])
        for aggregate, scope, section_id in ((course, "course", None), (section, "section", 1)):
            self.assertEqual(aggregate["analysis_scope"], scope)
            self.assertEqual(
                (aggregate["course_id"], aggregate["section_id"], aggregate["professor_id"]),
                (101, section_id, 15),
            )
            self.assertEqual((aggregate["review_count"], aggregate["analyzed_review_count"]), (3, 3))
        self.assertFalse(course["insufficient_data"])
        self.assertTrue(section["insufficient_data"])

    def test_section_does_not_inherit_missing_course_features(self):
        course, section = self.response["aggregated_results"]
        section["features"] = {}
        section["analyzed_review_count"] = 0
        section["insufficient_data"] = False
        result = convert_nlp_response(self.response)
        self.assertTrue(course["features"])
        preferred, fallback = result["preferred_results"]
        self.assertEqual(fallback, result["course_results"][0])
        self.assertEqual(preferred["section_id"], 1)
        self.assertEqual(preferred["raw_features"], {})
        self.assertEqual(preferred["dimensions"]["A"]["score_status"], "no_evidence")

    def test_course_only_result_remains_available(self):
        self.response["aggregated_results"].pop()
        result = convert_nlp_response(self.response)
        self.assertEqual(result["section_results"], [])
        self.assertEqual(result["preferred_results"], result["course_results"])

    def test_normal_section_only_replaces_course_for_its_own_professor(self):
        course, section = self.response["aggregated_results"]
        section["insufficient_data"] = False
        self.response["aggregated_results"].extend([
            dict(course, professor_id=16), dict(section, professor_id=17),
        ])
        preferred = convert_nlp_response(self.response)["preferred_results"]
        self.assertCountEqual([(row["section_id"], row["professor_id"]) for row in preferred],
                              [(1, 15), (1, 17), (None, 16)])

    def test_mixed_sections_keep_only_scorable_sections_for_same_professor(self):
        course, section = self.response["aggregated_results"]
        self.response["aggregated_results"].extend([
            dict(section, section_id=2, insufficient_data=False),
            dict(section, section_id=3, insufficient_data=False),
            dict(section, professor_id=16), dict(course),
        ])
        preferred = convert_nlp_response(self.response)["preferred_results"]
        self.assertCountEqual([(row["section_id"], row["professor_id"]) for row in preferred],
                              [(2, 15), (3, 15)])

    def test_insufficient_or_unscorable_course_cannot_be_a_fallback(self):
        course, section = self.response["aggregated_results"]
        for invalid_course in (dict(course, insufficient_data=True), dict(course, features={})):
            with self.subTest(course=invalid_course):
                self.response["aggregated_results"] = [invalid_course, section]
                self.assertEqual(convert_nlp_response(self.response)["preferred_results"], [])

    def test_missing_and_null_professor_ids_share_only_the_unidentified_group(self):
        course, section = self.response["aggregated_results"]
        unidentified_course = dict(course, professor_id=None)
        del section["professor_id"]
        self.response["aggregated_results"] = [unidentified_course, section, dict(section, professor_id=16)]
        fallback, = convert_nlp_response(self.response)["preferred_results"]
        self.assertEqual((fallback["section_id"], fallback["professor_id"]), (None, None))
        self.response["aggregated_results"] = [course, dict(section, insufficient_data=False)]
        preferred = convert_nlp_response(self.response)["preferred_results"]
        self.assertCountEqual([(row["section_id"], row["professor_id"]) for row in preferred],
                              [(1, None), (None, 15)])

    def test_mapping_preserves_uncertain_stats_and_leaves_scores_null(self):
        section, = load_course_features(SAMPLE)["section_results"]
        expected = {
            "A": {"discussion"}, "B": {"group_activity"}, "C": set(),
            "D": {"class_style"}, "E": {"question_response", "feedback"},
            "F": set(), "G": {"class_structure"},
        }
        for dimension, names in expected.items():
            with self.subTest(dimension=dimension):
                details = section["dimensions"][dimension]
                self.assertEqual(set(details["source_features"]), names)
                self.assertEqual(details["score_status"], "insufficient_data")
        self.assertEqual(section["scores"], dict.fromkeys("ABCDEFG"))
        self.assertEqual(section["nlp_scores"], self.response["aggregated_results"][1]["scores"])
        self.assertEqual(section["raw_features"], self.response["aggregated_results"][1]["features"])
        self.assertEqual(section["raw_features"]["class_structure"]["value_distribution"],
                         {"structured": 2, "free": 1})
        self.assertEqual(section["raw_features"]["question_response"]["frequency_distribution"]["unknown"], 2)
        self.assertAlmostEqual(
            section["dimensions"]["E"]["source_features"]["question_response"]["mentions_per_analyzed_review"],
            2 / 3,
        )

    def test_sample_course_scores_from_null_nlp_scores(self):
        course, = load_course_features(SAMPLE)["course_results"]
        self.assertEqual(course["nlp_scores"], dict.fromkeys("ABCDEFG"))
        self.assertEqual(
            course["scores"],
            {"A": 5.0, "B": None, "C": None, "D": 2.0, "E": 5, "F": None, "G": 11 / 3},
        )
        self.assertEqual(course["dimensions"]["D"]["score_evidence"], [
            {"feature": "class_style", "field": "value_distribution", "label": "theory", "count": 1, "score": 1},
            {"feature": "class_style", "field": "value_distribution", "label": "mixed", "count": 1, "score": 3},
        ])
        self.assertEqual(course["raw_features"]["class_structure"]["value_distribution"],
                         {"structured": 2, "free": 1})

    def test_frequency_average_excludes_absence_and_unknown(self):
        aggregate = self.response["aggregated_results"][0]
        aggregate["review_count"] = aggregate["analyzed_review_count"] = 8
        stats = aggregate["features"]["discussion"]
        stats.update(mention_count=8, present_count=6, absent_count=2)
        stats["frequency_distribution"] = {"low": 1, "medium": 2, "high": 1, "unknown": 4}
        course, = convert_nlp_response(self.response)["course_results"]
        self.assertEqual(course["scores"]["A"], (1 * 2 + 2 * 3 + 1 * 5) / 4)
        self.assertEqual(
            {item["label"]: item["count"] for item in course["dimensions"]["A"]["score_evidence"]},
            {"low": 1, "medium": 2, "high": 1},
        )

    def test_assessment_style_scores_use_review_counts(self):
        aggregate = self.response["aggregated_results"][0]
        for distribution, expected in (
            ({"exam": 1}, 1),
            ({"mixed": 2}, 3),
            ({"assignment": 1}, 5),
            ({"exam": 2, "assignment": 3, "unknown": 1}, 3.4),
            ({"unknown": 1}, None),
            ({}, None),
        ):
            with self.subTest(distribution=distribution):
                aggregate["review_count"] = aggregate["analyzed_review_count"] = 6
                count = sum(distribution.values())
                aggregate["features"]["assessment_style"] = {
                    "category": "assessment",
                    "mention_count": count,
                    "present_count": count,
                    "absent_count": 0,
                    "frequency_distribution": {"unknown": count},
                    "value_distribution": distribution,
                }
                course, = convert_nlp_response(self.response)["course_results"]
                self.assertEqual(course["scores"]["C"], expected)

        aggregate["features"]["assessment_style"]["value_distribution"] = {"exam": 1}
        aggregate["features"]["assessment_style"].update(mention_count=1, present_count=1)
        aggregate["insufficient_data"] = True
        course, = convert_nlp_response(self.response)["course_results"]
        self.assertIsNone(course["scores"]["C"])
        self.assertEqual(course["dimensions"]["C"]["score_status"], "insufficient_data")

    def test_unknown_and_unconfirmed_labels_never_supply_a_score(self):
        aggregate = self.response["aggregated_results"][0]
        aggregate["features"]["discussion"]["frequency_distribution"] = {"unknown": 1}
        aggregate["features"]["class_style"]["value_distribution"] = {"unknown": 1, "practical": 1}
        for name in ("question_response", "feedback"):
            aggregate["features"][name]["value_distribution"] = {"unknown": 1}
        course, = convert_nlp_response(self.response)["course_results"]
        for dimension in "ABDEF":
            with self.subTest(dimension=dimension):
                self.assertIsNone(course["scores"][dimension])
                self.assertEqual(course["dimensions"][dimension]["score_evidence"], [])
        self.assertEqual(course["dimensions"]["A"]["score_unavailable_reason"], "no_scorable_labels")
        self.assertEqual(course["dimensions"]["B"]["score_unavailable_reason"], "no_scorable_labels")
        self.assertEqual(course["dimensions"]["F"]["score_unavailable_reason"], "no_mapped_feature_statistics")

    def test_activity_mappings_and_frequency_points(self):
        for dimension, category, names in (
            ("A", "participation", ("presentation", "discussion")),
            ("B", "collaboration", ("team_project", "group_assignment", "group_activity")),
        ):
            for name in names:
                for label, score in (("low", 2), ("medium", 3), ("high", 5), ("unknown", None)):
                    with self.subTest(name=name, label=label):
                        stats = {
                            "category": category, "mention_count": 3, "present_count": 3,
                            "absent_count": 0, "frequency_distribution": {label: 3},
                            "value_distribution": {},
                        }
                        self.response["aggregated_results"][0]["features"] = {name: stats}
                        course, = convert_nlp_response(self.response)["course_results"]
                        self.assertEqual(course["scores"][dimension], score)
                        stats["category"] = "difficulty"
                        course, = convert_nlp_response(self.response)["course_results"]
                        self.assertIsNone(course["scores"][dimension])

    def test_activity_dimension_uses_highest_independent_feature_average(self):
        aggregate = self.response["aggregated_results"][0]
        aggregate["features"] = {
            name: {
                "category": "collaboration", "mention_count": 2, "present_count": 2,
                "absent_count": 0, "frequency_distribution": distribution,
                "value_distribution": {},
            }
            for name, distribution in (
                ("team_project", {"medium": 1, "high": 1}),
                ("group_assignment", {"low": 2}),
                ("group_activity", {"medium": 2}),
            )
        }
        course, = convert_nlp_response(self.response)["course_results"]
        self.assertEqual(course["scores"]["B"], 4)
        self.assertEqual(
            {item["feature"] for item in course["dimensions"]["B"]["score_evidence"]},
            {"team_project"},
        )

    def test_activity_absence_requires_explicit_absence_of_all_features(self):
        for dimension, category, names in (
            ("A", "participation", ("presentation", "discussion")),
            ("B", "collaboration", ("team_project", "group_assignment", "group_activity")),
        ):
            absent = {
                "category": category, "mention_count": 1, "present_count": 0,
                "absent_count": 1, "frequency_distribution": {"unknown": 1},
                "value_distribution": {},
            }
            for last, expected in (
                (absent, 1),
                (None, None),
                (dict(absent, absent_count=0), None),
                (dict(absent, absent_count=0, present_count=1), None),
                (dict(absent, mention_count=2, frequency_distribution={"unknown": 2}), None),
                (dict(absent, mention_count=2, present_count=1, frequency_distribution={"unknown": 2}), None),
            ):
                with self.subTest(dimension=dimension, last=last):
                    features = dict.fromkeys(names[:-1], absent)
                    if last is not None:
                        features[names[-1]] = last
                    self.response["aggregated_results"][0]["features"] = features
                    course, = convert_nlp_response(self.response)["course_results"]
                    self.assertEqual(course["scores"][dimension], expected)

    def test_unflagged_section_uses_its_own_practice_distribution(self):
        section = self.response["aggregated_results"][1]
        section["insufficient_data"] = False
        section["features"] = {"class_style": section["features"]["class_style"]}
        section["features"]["class_style"]["value_distribution"] = {"practice": 1, "theory": 1}
        preferred, = convert_nlp_response(self.response)["preferred_results"]
        self.assertEqual(preferred["scores"]["D"], 3.0)
        self.assertIsNone(preferred["scores"]["A"])
        self.assertEqual(preferred["raw_features"]["class_style"]["value_distribution"],
                         {"practice": 1, "theory": 1})

    def test_zero_reviews_do_not_produce_coverage_values(self):
        aggregate = self.response["aggregated_results"][1]
        aggregate["review_count"] = aggregate["analyzed_review_count"] = 0
        aggregate["features"]["discussion"]["mention_count"] = 0
        section, = convert_nlp_response(self.response)["section_results"]
        self.assertEqual(
            section["dimensions"]["A"]["source_features"]["discussion"],
            {"mentions_per_review": None, "mentions_per_analyzed_review": None},
        )

    def test_evidence_references_resolve_to_original_review_features(self):
        result = convert_nlp_response(self.response)
        self.assertEqual(result["analysis_results"], self.response["analysis_results"])
        discussion, = [item for item in result["unscoped_evidence"] if item["feature"] == "discussion"]
        reference, = discussion["references"]
        review = result["analysis_results"][reference["analysis_result_index"]]
        self.assertEqual(review["review_id"], reference["review_id"])
        self.assertEqual(review["review_id"], "demo_003")
        self.assertEqual(review["features"][reference["feature_index"]], self.response["analysis_results"][2]["features"][3])

    def test_missing_and_invalid_inputs(self):
        for response in (None, {}, {"analysis_results": {}, "aggregated_results": []}):
            with self.subTest(response=response), self.assertRaises(ValueError):
                convert_nlp_response(response)
        aggregate = self.response["aggregated_results"][1]
        for key, value in (
            ("section_id", None), ("course_id", True), ("analysis_scope", "review"),
            ("review_count", -1), ("analyzed_review_count", 4), ("insufficient_data", 1),
            ("scores", {}), ("features", []),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                convert_nlp_response(dict(self.response, aggregated_results=[dict(aggregate, **{key: value})]))
        del aggregate["section_id"]
        with self.assertRaisesRegex(ValueError, "section_id is missing"):
            convert_nlp_response(self.response)

    def test_invalid_nested_types(self):
        feature = self.response["analysis_results"][0]["features"][0]
        evidence = feature["evidence"]
        feature["evidence"] = []
        with self.assertRaisesRegex(ValueError, "evidence"):
            convert_nlp_response(self.response)
        feature["evidence"] = evidence
        stats = self.response["aggregated_results"][0]["features"]["discussion"]
        stats["frequency_distribution"]["high"] = True
        with self.assertRaisesRegex(ValueError, "frequency_distribution.high"):
            convert_nlp_response(self.response)

    def test_survey_dimensions_align_and_existing_recommender_still_works(self):
        section, = load_course_features(SAMPLE)["section_results"]
        survey_scores = score_preferences({
            f"{dimension}{number}": 3 for dimension in "ABCDEFG" for number in range(1, 5)
        })
        self.assertEqual(section["scores"].keys(), survey_scores.keys())
        self.assertEqual(recommend(STUDENT, courses=COURSES)["recommendations"][0]["course_id"], "A")


if __name__ == "__main__":
    unittest.main()
