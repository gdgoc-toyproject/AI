"""Verify the HTTP contract against the existing recommendation pipeline."""

import json
import unittest
from pathlib import Path
from typing import get_args
from unittest.mock import patch

from fastapi.testclient import TestClient

from recommendation import recommend_ag
from recommendation.api import AvoidanceCode, create_app, get_nlp_provider
from recommendation.course_features import convert_nlp_response, load_course_features
from recommendation.survey_scoring import score_importance, score_preferences
from review_analysis.avoidance_aggregator import AVOIDANCE_KEYS
from review_analysis.course_review_aggregator import aggregate_reviews


SAMPLE = Path(__file__).resolve().parents[1] / "data" / "samples" / "nlp_response.json"
RECOMMENDABLE_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "nlp_response_recommendable.json"
AVOIDANCE_FIXTURE = RECOMMENDABLE_FIXTURE.with_name("nlp_response_avoidance_boundaries.json")
LATEST_SAMPLE = SAMPLE.with_name("nlp_response_1209.json")
COURSE_101_SAMPLE = SAMPLE.with_name("nlp_response_course101.json")


class RecommendationApiTests(unittest.TestCase):
    def setUp(self):
        self.app = create_app(top_n=2)
        self.client = self.enterContext(TestClient(self.app))
        self.nlp = json.loads(SAMPLE.read_text(encoding="utf-8-sig"))
        self.app.dependency_overrides[get_nlp_provider] = lambda: lambda: self.nlp
        self.payload = {
            "user_id": 1,
            "answers": [
                {"question_id": number, "answer": 2 if number % 4 == 0 else 4}
                for number in range(1, 29)
            ],
            "importance_weights": [
                {"question_id": number, "weight": number % 5 + 1} for number in range(1, 8)
            ],
        }

    def post(self):
        return self.client.post("/api/v1/recommend", json=self.payload)

    def test_health_and_openapi(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})
        self.assertEqual(self.client.get("/docs").status_code, 200)
        schema = self.client.get("/openapi.json").json()
        self.assertIn("/api/v1/recommend", schema["paths"])
        checked_in = SAMPLE.parents[2] / "recommendation-openapi.json"
        self.assertEqual(schema, json.loads(checked_in.read_text(encoding="utf-8")))

    def test_assessment_style_reranks_independently_of_exam_avoidance(self):
        nlp = json.loads(AVOIDANCE_FIXTURE.read_text(encoding="utf-8"))
        self.payload.update(
            nlp_response=nlp,
            answers=[
                {"question_id": number, "answer": 1 if number % 4 == 0 else 5}
                for number in range(1, 29)
            ],
            importance_weights=[{"question_id": number, "weight": 1} for number in range(1, 8)],
        )

        def ranked_scores():
            response = self.post()
            self.assertEqual(response.status_code, 200, response.text)
            return [
                (row["section_id"], row["professor_id"], row["match_score"])
                for row in response.json()["recommendations"]
            ]

        self.assertEqual(ranked_scores(), [(1, 15, 100), (2, 15, 37.5)])

        for aggregate, style in zip(nlp["aggregated_results"], ("exam", "assignment")):
            aggregate["features"]["assessment_style"] = {
                "category": "assessment",
                "mention_count": 1,
                "present_count": 1,
                "absent_count": 0,
                "frequency_distribution": {"unknown": 1},
                "value_distribution": {style: 1},
            }
        self.assertEqual(ranked_scores(), [(2, 15, 68.75), (1, 15, 50)])

        self.payload["avoidances"] = ["EXAM_HEAVY"]
        self.assertEqual(ranked_scores(), [(2, 15, 68.75), (1, 15, 35)])

    def test_course_101_aggregate_sample_through_http(self):
        aggregate_sample = json.loads(COURSE_101_SAMPLE.read_text(encoding="utf-8-sig"))
        self.assertNotIn("analysis_results", aggregate_sample)
        self.payload["nlp_response"] = aggregate_sample
        invalid = self.post()
        self.assertEqual(invalid.status_code, 422)
        self.assertIn("analysis_results", invalid.json()["detail"][0]["msg"])

        # Provide the required envelope without inventing any review-level records.
        self.payload["nlp_response"] = dict(aggregate_sample, analysis_results=[])
        preferred, = convert_nlp_response(self.payload["nlp_response"])["preferred_results"]
        self.assertFalse(preferred["insufficient_data"])
        self.assertEqual(preferred["analyzed_review_count"], 6)
        self.assertEqual(preferred["scores"], dict.fromkeys("ABCDEFG") | {"B": 5, "E": 11 / 3, "F": 5})
        features = preferred["raw_features"]
        self.assertEqual(features["group_activity"]["frequency_distribution"]["high"], 1)
        section = next(row for row in aggregate_sample["aggregated_results"] if row["section_id"] == 1)
        activity_only, = convert_nlp_response({
            "analysis_results": [],
            "aggregated_results": [dict(section, features={"group_activity": features["group_activity"]})],
        })["preferred_results"]
        self.assertEqual(activity_only["scores"]["B"], 5)

        base = (3 * 75 + 275 / 3 + 2 * 75) / 6
        for codes, score, labels in (
            ([], base, ()),
            (["TEAM_PROJECT"], base - 7.5, ("팀 프로젝트",)),
            (["WEEKLY_ASSIGNMENT"], base - 7.5, ("주기적 과제",)),
            (["TEAM_PROJECT", "WEEKLY_ASSIGNMENT"], base - 15, ("팀 프로젝트", "주기적 과제")),
        ):
            with self.subTest(codes=codes):
                self.payload["avoidances"] = codes
                response = self.post()
                self.assertEqual(response.status_code, 200, response.text)
                row, = response.json()["recommendations"]
                self.assertEqual((row["course_id"], row["section_id"], row["rank"]), (101, 1, 1))
                self.assertAlmostEqual(row["match_score"], score)
                self.assertEqual(len(row["cautions"]), len(labels))
                for label, warning in zip(labels, row["cautions"]):
                    self.assertIn("팀 프로젝트" if label == "팀 프로젝트" else "정기적으로", warning)
                    self.assertIn("후기", warning)

    def test_avoidances_preserve_existing_recommendations(self):
        self.payload["nlp_response"] = json.loads(RECOMMENDABLE_FIXTURE.read_text(encoding="utf-8"))
        baseline = self.post()
        self.assertEqual(baseline.status_code, 200)
        self.assertEqual(len(baseline.json()["recommendations"]), 2)
        for codes in ([], [
            "PRESENTATION", "TEAM_PROJECT", "WEEKLY_ASSIGNMENT", "EXAM_HEAVY", "STRICT_ATTENDANCE",
        ]):
            with self.subTest(codes=codes):
                self.payload["avoidances"] = codes
                response = self.post()
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json(), baseline.json())

    def test_invalid_avoidances_return_422(self):
        for codes in (
            ["PRESENTATION", "PRESENTATION"], ["UNKNOWN"], ["presentation"], [""],
            None, "TEAM_PROJECT", {"TEAM_PROJECT": True}, 1, [1], [True], [None],
        ):
            with self.subTest(codes=codes):
                self.payload["avoidances"] = codes
                response = self.post()
                self.assertEqual(response.status_code, 422, response.text)
                self.assertEqual(response.json()["detail"][0]["loc"][:2], ["body", "avoidances"])

    def test_review_count_penalty_boundaries(self):
        self.payload["nlp_response"] = json.loads(AVOIDANCE_FIXTURE.read_text(encoding="utf-8"))
        baseline = self.post().json()["recommendations"]
        self.assertEqual([(row["section_id"], row["match_score"]) for row in baseline], [(1, 75), (2, 62.5)])
        self.payload["avoidances"] = []
        self.assertEqual(self.post().json()["recommendations"], baseline)
        for code, points in zip(AVOIDANCE_KEYS, (7.5, 7.5, 15, 15, 15), strict=True):
            with self.subTest(code=code):
                self.payload["avoidances"] = [code]
                response = self.post()
                self.assertEqual(response.status_code, 200, response.text)
                rows = {row["section_id"]: row for row in response.json()["recommendations"]}
                self.assertEqual(rows[1]["match_score"], 75 - points)
                self.assertEqual(len(rows[1]["cautions"]), 1)
                self.assertNotRegex(rows[1]["cautions"][0], r"감점|[0-9]")
                self.assertEqual(rows[2]["match_score"], 62.5)
                self.assertEqual(rows[2]["cautions"], [])

    def test_combined_penalties_rerank_and_keep_all_cautions_at_cap(self):
        self.payload["nlp_response"] = json.loads(AVOIDANCE_FIXTURE.read_text(encoding="utf-8"))
        self.payload["avoidances"] = ["PRESENTATION", "TEAM_PROJECT"]
        rows = self.post().json()["recommendations"]
        self.assertEqual([(row["section_id"], row["match_score"]) for row in rows], [(2, 62.5), (1, 60)])
        self.assertIn("발표 활동이 있다는 후기가 있어요.", rows[1]["cautions"])

        self.payload["avoidances"] = list(AVOIDANCE_KEYS)
        rows = self.post().json()["recommendations"]
        self.assertEqual([(row["section_id"], row["match_score"]) for row in rows], [(2, 62.5), (1, 45)])
        self.assertEqual(rows[1]["cautions"], [
            "발표 활동이 있다는 후기가 있어요.",
            "팀 프로젝트나 조별 과제가 있다는 후기가 있어요.",
            "과제가 정기적으로 나온다는 후기가 있어요.",
            "시험이 잦거나 비중이 높거나 부담이 크다는 후기가 있어요.",
            "출석을 엄격하게 확인한다는 후기가 있어요.",
        ])

        for answer in self.payload["answers"]:
            answer["answer"] = 6 - answer["answer"]
        rows = {row["section_id"]: row for row in self.post().json()["recommendations"]}
        self.assertEqual(rows[1]["match_score"], 0)

    def test_section_and_course_fallback_use_their_own_avoidance_counts(self):
        nlp = json.loads(AVOIDANCE_FIXTURE.read_text(encoding="utf-8"))
        first, second = nlp["aggregated_results"]
        nlp["aggregated_results"].append(dict(first, analysis_scope="course", section_id=None))
        first["insufficient_data"] = True
        del second["avoidance_counts"]
        self.payload.update(nlp_response=nlp, avoidances=list(AVOIDANCE_KEYS))
        rows = self.post().json()["recommendations"]
        self.assertEqual([(row["section_id"], row["professor_id"], row["match_score"]) for row in rows],
                         [(2, 15, 62.5)])
        self.assertEqual(rows[0]["cautions"], [])
        second["insufficient_data"] = True
        row, = self.post().json()["recommendations"]
        self.assertEqual((row["section_id"], row["professor_id"], row["match_score"]), (None, 15, 45))
        self.assertEqual(len(row["cautions"]), 5)

    def test_optional_professor_id_and_invalid_aggregate_fields(self):
        self.payload["nlp_response"] = json.loads(AVOIDANCE_FIXTURE.read_text(encoding="utf-8"))
        baseline = self.post().json()
        first, second = self.payload["nlp_response"]["aggregated_results"]
        first["professor_id"] = None
        del second["professor_id"]
        response = self.post()
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), {
            "recommendations": [dict(row, professor_id=None) for row in baseline["recommendations"]],
        })
        for field, invalid in (
            ("professor_id", "15"), ("professor_id", True), ("course_id", None), ("section_id", None),
            ("avoidance_counts", []), ("avoidance_counts", {"PRESENTATION": True}),
            ("avoidance_counts", {"PRESENTATION": -1}), ("avoidance_counts", {"PRESENTATION": 1.5}),
        ):
            with self.subTest(field=field, invalid=invalid), patch.dict(first, {field: invalid}):
                response = self.post()
                self.assertEqual(response.status_code, 422, response.text)
                self.assertIn(field, response.json()["detail"][0]["msg"])
        for field in ("course_id", "section_id"):
            with self.subTest(missing=field), patch.dict(first):
                del first[field]
                self.assertEqual(self.post().status_code, 422)

    def test_saved_23_review_sample_replays_and_reaches_the_recommender(self):
        nlp = json.loads(LATEST_SAMPLE.read_text(encoding="utf-8-sig"))
        reviews_path = SAMPLE.parents[2] / "review_analysis" / "synthetic_reviews.json"
        reviews = json.loads(reviews_path.read_text(encoding="utf-8-sig"))["reviews"]
        saved_review_ids = {review["review_id"] for review in nlp["analysis_results"]}
        self.assertEqual(len(saved_review_ids), 23)
        saved_reviews = [review for review in reviews if review["review_id"] in saved_review_ids]
        self.assertEqual(len(saved_reviews), 23)
        self.assertEqual(set(get_args(AvoidanceCode)), set(AVOIDANCE_KEYS))
        replayed = aggregate_reviews(saved_reviews, {"results": nlp["analysis_results"]})
        self.assertEqual(replayed["results"], nlp["aggregated_results"])

        converted = convert_nlp_response(nlp)
        sections = {(row["course_id"], row["section_id"]): row for row in converted["preferred_results"]}
        self.assertEqual(sections[(103, 1)]["avoidance_counts"], dict.fromkeys(AVOIDANCE_KEYS, 1))
        self.assertEqual(sections[(103, 2)]["avoidance_counts"], dict.fromkeys(AVOIDANCE_KEYS, 0))
        self.assertIn("presentation", sections[(103, 1)]["raw_features"])
        self.assertEqual(sections[(103, 1)]["scores"]["A"], 5)
        self.assertEqual(sections[(103, 2)]["scores"]["D"], 5)
        self.payload.update(nlp_response=nlp, avoidances=list(AVOIDANCE_KEYS))
        response = self.post()
        self.assertEqual(response.status_code, 200, response.text)
        first, second = response.json()["recommendations"]
        self.assertEqual((first["course_id"], first["section_id"], first["rank"]), (103, 2, 1))
        self.assertAlmostEqual(first["match_score"], 665 / 9)
        self.assertEqual((second["course_id"], second["section_id"], second["rank"]), (101, 1, 2))
        self.assertAlmostEqual(second["match_score"], 565 / 9)

    def test_expanded_synthetic_reviews_are_grouped_by_professor(self):
        reviews_path = SAMPLE.parents[2] / "review_analysis" / "synthetic_reviews.json"
        reviews = json.loads(reviews_path.read_text(encoding="utf-8-sig"))["reviews"]
        self.assertEqual(len(reviews), 50)
        self.assertEqual(len({review["review_id"] for review in reviews}), 50)

        analysis = {"results": [{"review_id": review["review_id"], "features": []} for review in reviews]}
        results = aggregate_reviews(reviews, analysis)["results"]
        course_rows = [row for row in results if row["analysis_scope"] == "course"]
        self.assertEqual(sum(row["analyzed_review_count"] for row in course_rows), 50)
        self.assertCountEqual(
            [(row["professor_id"], row["analyzed_review_count"]) for row in course_rows if row["course_id"] == 104],
            [(18, 4), (19, 4)],
        )

    def test_same_section_keeps_professor_features_and_avoidance_counts_separate(self):
        reviews = [
            {"review_id": "r1", "course_id": 104, "section_id": 1, "professor_id": 18},
            {"review_id": "r2", "course_id": 104, "section_id": 1, "professor_id": 19},
        ]
        results = aggregate_reviews(reviews, {"results": [
            {"review_id": "r1", "features": [
                {"category": "assessment", "feature": "assessment_style", "status": "present",
                 "frequency": "unknown", "value": "exam", "count": None},
                {"category": "participation", "feature": "presentation", "status": "present",
                 "frequency": "high", "value": "individual", "count": None},
            ]},
            {"review_id": "r2", "features": [
                {"category": "assessment", "feature": "assessment_style", "status": "present",
                 "frequency": "unknown", "value": "assignment", "count": None},
            ]},
        ]})["results"]
        sections = {row["professor_id"]: row for row in results if row["analysis_scope"] == "section"}
        self.assertEqual(set(sections), {18, 19})
        for professor_id, style in ((18, "exam"), (19, "assignment")):
            row = sections[professor_id]
            self.assertEqual((row["section_id"], row["analyzed_review_count"]), (1, 1))
            self.assertEqual(row["features"]["assessment_style"]["value_distribution"], {style: 1})
        self.assertEqual(sections[18]["avoidance_counts"]["PRESENTATION"], 1)
        self.assertIsNone(sections[19]["avoidance_counts"]["PRESENTATION"])

    def test_ranked_sections_match_existing_algorithm(self):
        course = self.nlp["aggregated_results"][0]
        self.nlp["aggregated_results"].pop()  # Compare normal sections without a fallback.
        for section_id in range(2, 5):
            self.nlp["aggregated_results"].append(
                dict(course, analysis_scope="section", section_id=section_id)
            )
        self.payload["answers"][0]["answer"] = 1
        self.payload["answers"].reverse()
        self.payload["importance_weights"].reverse()
        responses = {
            f"{dimension}{number}": 2 if number == 4 else 4
            for dimension in "ABCDEFG" for number in range(1, 5)
        }
        responses["A1"] = 1
        weights = dict(zip(("W-A", "W-B", "W-C", "W-D", "W-E", "W-F", "W-G"), (2, 3, 4, 5, 1, 2, 3)))
        expected = recommend_ag(
            score_preferences(responses), score_importance(weights),
            convert_nlp_response(self.nlp)["preferred_results"],
        )

        response = self.post()
        self.assertEqual(response.status_code, 200, response.text)
        rows = response.json()["recommendations"]
        self.assertEqual([row["section_id"] for row in rows], [2, 3])
        for row, original in zip(rows, expected["recommendations"]):
            self.assertEqual(row, {
                "course_id": original["course_id"],
                "section_id": original["section_id"],
                "professor_id": original["professor_id"],
                "rank": original["rank"],
                "match_score": original["match_score"],
                "reason": "\n".join(original["recommendation_reason"]),
                "cautions": original["cautions"],
            })
        self.payload["user_id"] = 999
        self.assertEqual(self.post().json(), response.json())

    def test_original_sample_returns_course_fallback(self):
        response = self.post()
        self.assertEqual(response.status_code, 200)
        row, = response.json()["recommendations"]
        self.assertEqual((row["course_id"], row["section_id"], row["professor_id"]), (101, None, 15))

    def test_course_scope_has_null_section_id(self):
        self.nlp["aggregated_results"].pop()
        response = self.post()
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.json()["recommendations"][0]["section_id"])

    def test_explicit_file_provider(self):
        self.app.dependency_overrides.clear()
        with patch.dict("os.environ", {"RECOMMENDATION_NLP_JSON_PATH": str(SAMPLE)}):
            response = self.post()
        self.assertEqual(response.status_code, 200)
        row, = response.json()["recommendations"]
        self.assertEqual((row["course_id"], row["section_id"], row["professor_id"]), (101, None, 15))

    def test_recommendable_fixture_matches_existing_algorithm(self):
        self.app.dependency_overrides.clear()
        with patch.dict("os.environ", {"RECOMMENDATION_NLP_JSON_PATH": str(RECOMMENDABLE_FIXTURE)}):
            response = self.post()
        self.assertEqual(response.status_code, 200, response.text)
        rows = response.json()["recommendations"]
        self.assertEqual([(row["course_id"], row["section_id"]) for row in rows], [(901, 1), (902, 2)])
        self.assertEqual(rows[0]["match_score"], 75)
        self.assertTrue(rows[1]["cautions"])

        student = dict.fromkeys("ABCDEFG", 4)
        weights = dict(zip("ABCDEFG", (2, 3, 4, 5, 1, 2, 3)))
        candidates = load_course_features(RECOMMENDABLE_FIXTURE)["preferred_results"]
        expected = recommend_ag(student, weights, candidates, top_n=2)["recommendations"]
        self.assertEqual(rows, [
            {
                "course_id": row["course_id"],
                "section_id": row["section_id"],
                "professor_id": row["professor_id"],
                "rank": row["rank"],
                "match_score": row["match_score"],
                "reason": "\n".join(row["recommendation_reason"]),
                "cautions": row["cautions"],
            }
            for row in expected
        ])

    def test_unconfigured_or_invalid_data_source_returns_503(self):
        self.nlp.clear()
        self.assertEqual(self.post().status_code, 503)
        self.app.dependency_overrides.clear()
        with patch.dict("os.environ", {"RECOMMENDATION_NLP_JSON_PATH": ""}):
            response = self.post()
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {"detail": "Course data source is not configured"})

    def test_request_data_matches_file_response_and_does_not_leak(self):
        self.app.dependency_overrides.clear()
        path_key = "RECOMMENDATION_NLP_JSON_PATH"
        with patch.dict("os.environ", {path_key: str(RECOMMENDABLE_FIXTURE)}):
            from_file = self.post()
        self.assertEqual(from_file.status_code, 200, from_file.text)

        self.payload["nlp_response"] = json.loads(RECOMMENDABLE_FIXTURE.read_text(encoding="utf-8"))
        with patch.dict("os.environ", {path_key: ""}):
            from_request = self.post()
            self.assertEqual(from_request.status_code, 200, from_request.text)
            self.assertEqual(from_request.json(), from_file.json())
            self.assertEqual(len(from_request.json()["recommendations"]), 2)
            self.payload.pop("nlp_response")
            self.payload["user_id"] = 2
            self.assertEqual(self.post().status_code, 503)

    def test_request_data_takes_precedence_even_when_empty(self):
        self.app.dependency_overrides.clear()
        with patch.dict("os.environ", {"RECOMMENDATION_NLP_JSON_PATH": str(RECOMMENDABLE_FIXTURE)}):
            unscorable = dict(self.nlp, aggregated_results=[
                dict(row, features={}) for row in self.nlp["aggregated_results"]
            ])
            for nlp in (unscorable, {"analysis_results": [], "aggregated_results": []}):
                with self.subTest(aggregates=len(nlp["aggregated_results"])):
                    self.payload["nlp_response"] = nlp
                    response = self.post()
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertEqual(response.json(), {"recommendations": []})
            self.payload["nlp_response"] = None
            response = self.post()
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(len(response.json()["recommendations"]), 2)

    def test_invalid_request_data_does_not_fall_back(self):
        section = self.nlp["aggregated_results"][1]
        for nlp in (
            [],
            {},
            dict(self.nlp, aggregated_results={}),
            dict(self.nlp, aggregated_results=[dict(section, course_id="101")]),
            dict(self.nlp, aggregated_results=[dict(section, section_id=None)]),
            dict(self.nlp, aggregated_results=[dict(section, scores={})]),
        ):
            with self.subTest(nlp_type=type(nlp), keys=list(nlp)):
                self.payload["nlp_response"] = nlp
                response = self.post()
                self.assertEqual(response.status_code, 422, response.text)
                self.assertEqual(response.json()["detail"][0]["loc"][:2], ["body", "nlp_response"])

    def test_request_data_prefers_section_and_preserves_ids(self):
        fixture = json.loads(RECOMMENDABLE_FIXTURE.read_text(encoding="utf-8"))
        section = fixture["aggregated_results"][0]
        fixture["aggregated_results"] = [section, dict(section, analysis_scope="course", section_id=None)]
        self.payload["nlp_response"] = fixture
        response = self.post()
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual([
            (row["course_id"], row["section_id"]) for row in response.json()["recommendations"]
        ], [(section["course_id"], section["section_id"])])

    def test_missing_file_returns_503(self):
        self.app.dependency_overrides.clear()
        missing_path = RECOMMENDABLE_FIXTURE.with_name("missing.json")
        with patch.dict("os.environ", {"RECOMMENDATION_NLP_JSON_PATH": str(missing_path)}):
            response = self.post()
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {"detail": "Course data is unavailable or invalid"})

    def test_invalid_question_lists_return_422(self):
        for field, value_key, maximum in (("answers", "answer", 28), ("importance_weights", "weight", 7)):
            entries = self.payload[field]
            first = entries[0]
            for label, replacement in (
                ("missing", None),
                ("duplicate", dict(first, question_id=2)),
                ("out of range", dict(first, question_id=maximum + 1)),
                ("string id", dict(first, question_id="1")),
                ("boolean id", dict(first, question_id=True)),
                ("out of range value", dict(first, **{value_key: 6})),
                ("zero", dict(first, **{value_key: 0})),
                ("fraction", dict(first, **{value_key: 3.5})),
                ("float", dict(first, **{value_key: 4.0})),
                ("boolean", dict(first, **{value_key: True})),
                ("string", dict(first, **{value_key: "4"})),
            ):
                with self.subTest(field=field, error=label):
                    self.payload[field] = entries[1:] if replacement is None else [replacement, *entries[1:]]
                    response = self.post()
                    self.assertEqual(response.status_code, 422, response.text)
                    self.assertEqual(response.json()["detail"][0]["loc"][:2], ["body", field])
            self.payload[field] = entries

    def test_user_id_is_required_and_integer(self):
        self.payload.pop("user_id")
        self.assertEqual(self.post().status_code, 422)
        self.payload["user_id"] = "1"
        self.assertEqual(self.post().status_code, 422)
