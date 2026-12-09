"""Verify the HTTP contract against the existing recommendation pipeline."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from recommendation import recommend_ag
from recommendation.api import create_app, get_nlp_provider
from recommendation.course_features import convert_nlp_response, load_course_features
from recommendation.survey_scoring import score_importance, score_preferences


SAMPLE = Path(__file__).resolve().parents[1] / "data" / "samples" / "nlp_response.json"
RECOMMENDABLE_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "nlp_response_recommendable.json"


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
        self.assertIn("/api/v1/recommend", self.client.get("/openapi.json").json()["paths"])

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

    def test_ranked_sections_match_existing_algorithm(self):
        course = self.nlp["aggregated_results"][0]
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
                "rank": original["rank"],
                "match_score": original["match_score"],
                "reason": " ".join(original["recommendation_reason"]),
                "cautions": original["cautions"],
            })
        self.payload["user_id"] = 999
        self.assertEqual(self.post().json(), response.json())

    def test_original_sample_returns_empty_recommendations(self):
        response = self.post()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"recommendations": []})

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
        self.assertEqual(response.json(), {"recommendations": []})

    def test_recommendable_fixture_matches_existing_algorithm(self):
        self.app.dependency_overrides.clear()
        with patch.dict("os.environ", {"RECOMMENDATION_NLP_JSON_PATH": str(RECOMMENDABLE_FIXTURE)}):
            response = self.post()
        self.assertEqual(response.status_code, 200, response.text)
        rows = response.json()["recommendations"]
        self.assertEqual([(row["course_id"], row["section_id"]) for row in rows], [(901, 1), (902, 2)])
        self.assertTrue(rows[0]["reason"])
        self.assertTrue(rows[1]["cautions"])

        student = dict.fromkeys("ABCDEFG", 4)
        weights = dict(zip("ABCDEFG", (2, 3, 4, 5, 1, 2, 3)))
        candidates = load_course_features(RECOMMENDABLE_FIXTURE)["preferred_results"]
        expected = recommend_ag(student, weights, candidates, top_n=2)["recommendations"]
        self.assertEqual(rows, [
            {
                "course_id": row["course_id"],
                "section_id": row["section_id"],
                "rank": row["rank"],
                "match_score": row["match_score"],
                "reason": " ".join(row["recommendation_reason"]),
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
            for nlp in (self.nlp, {"analysis_results": [], "aggregated_results": []}):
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
