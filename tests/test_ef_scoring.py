"""Offline E/F scoring and replay of the local Gemini response."""

import json
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from recommendation.api import create_app
from recommendation.course_features import convert_nlp_response


SAMPLE = Path(__file__).resolve().parents[1] / "data/samples/api_response_gemini_final.json"


def stats(category, **values):
    count = sum(values.values())
    return dict(category=category, mention_count=count, present_count=count, absent_count=0,
                frequency_distribution={"high": count}, value_distribution=values)


def convert(features, insufficient=False):
    aggregate = dict(analysis_scope="course", course_id=1, section_id=None, professor_id=1,
                     review_count=10, analyzed_review_count=10, insufficient_data=insufficient,
                     scores=dict.fromkeys("ABCDEFG"), features=features)
    return convert_nlp_response({"analysis_results": [], "aggregated_results": [aggregate]})["course_results"][0]


class ScoringTests(unittest.TestCase):
    def test_each_allowed_label(self):
        for dimension, category, name, labels in (
            ("E", "instructor", "question_response", ("insufficient", "mixed", "active")),
            ("E", "instructor", "feedback", ("not_provided", "mixed", "provided")),
            ("F", "difficulty", "difficulty", ("easy", "medium", "hard")),
            ("F", "assessment", "exam_difficulty", ("easy", "medium", "hard")),
            ("F", "difficulty", "workload", ("low", "medium", "high")),
            ("F", "difficulty", "pace", ("slow", "medium", "fast")),
        ):
            for label, expected in zip(labels, (1, 3, 5)):
                with self.subTest(name=name, label=label):
                    row = convert({name: stats(category, **{label: 1})})
                    self.assertEqual(row["scores"][dimension], expected)
        self.assertEqual(convert({"difficulty": stats("difficulty", mixed=1)})["scores"]["F"], 3)

    def test_observation_weights_and_exclusions(self):
        row = convert({
            "question_response": stats("instructor", active=1, insufficient=2, unknown=3),
            "feedback": stats("instructor", provided=1, active=2),
            "student_care": stats("instructor", insufficient=5),
            "professor_kindness": stats("instructor", kind=5),
            "difficulty": stats("difficulty", easy=2),
            "workload": stats("difficulty", high=1),
            "exam_difficulty": stats("assessment", mixed=5),
            "pace": stats("assessment", fast=5),
        })
        self.assertEqual(row["scores"]["E"], 3)
        self.assertAlmostEqual(row["scores"]["F"], 7 / 3)
        self.assertEqual(sum(x["count"] for x in row["dimensions"]["E"]["score_evidence"]), 4)

    def test_missing_wrong_category_and_insufficient(self):
        for row in (
            convert({}),
            convert({"feedback": stats("instructor", unknown=2), "pace": stats("difficulty", unknown=2)}),
            convert({"feedback": stats("assessment", provided=1), "exam_difficulty": stats("difficulty", hard=1)}),
            convert({"feedback": stats("instructor", provided=1), "pace": stats("difficulty", fast=1)}, True),
        ):
            for dimension in "EF":
                self.assertIsNone(row["scores"][dimension])
                self.assertEqual(row["dimensions"][dimension]["score_evidence"], [])


@unittest.skipUnless(SAMPLE.is_file(), "Local Gemini response is not tracked")
class GeminiReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(SAMPLE.read_text(encoding="utf-8-sig"))
        cls.result = convert_nlp_response(cls.data)

    def test_scores(self):
        self.assertEqual(len(self.result["analysis_results"]), 50)
        courses = {(r["course_id"], r["professor_id"]): r for r in self.result["course_results"]}
        self.assertEqual(len(courses), 6)
        self.assertEqual(courses[101, 15]["scores"]["E"], 3)
        self.assertEqual(courses[103, 17]["scores"]["C"], 3)
        self.assertAlmostEqual(courses[103, 17]["scores"]["F"], 26 / 6)
        sections = {(r["course_id"], r["section_id"]): r for r in self.result["section_results"]}
        self.assertEqual(len(sections), 8)
        self.assertEqual(sections[103, 1]["scores"]["F"], 5)
        self.assertEqual(sections[103, 2]["scores"]["F"], 4.2)
        self.assertTrue(sections[105, 2]["insufficient_data"])
        self.assertEqual(sections[105, 2]["scores"], dict.fromkeys("ABCDEFG"))

    def ranked(self, avoidances, limit=8):
        payload = dict(user_id=1, nlp_response=self.data, avoidances=avoidances,
                       answers=[dict(question_id=i, answer=2 if i % 4 == 0 else 4) for i in range(1, 29)],
                       importance_weights=[dict(question_id=i, weight=1) for i in range(1, 8)])
        with TestClient(create_app(top_n=limit)) as client:
            response = client.post("/api/v1/recommend", json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["recommendations"]

    def test_professor_and_fallback(self):
        rows = self.ranked([])
        self.assertEqual([(r["professor_id"], r["section_id"], r["match_score"])
                          for r in rows if r["course_id"] == 104], [(18, 1, 75), (19, 2, 25)])
        self.assertCountEqual([(r["professor_id"], r["section_id"])
                               for r in rows if r["course_id"] == 105], [(20, 1)])

    def test_gemini_reasons_are_nonempty_and_repeatable(self):
        rows = self.ranked([])
        self.assertEqual(rows, self.ranked([]))
        self.assertEqual(len(rows), 7)
        for row in rows:
            self.assertTrue(row["reason"].strip())
            self.assertNotRegex(row["reason"], r"[0-9]")

    def test_top_five_and_cautions(self):
        rows = self.ranked(["PRESENTATION", "TEAM_PROJECT"], 5)
        self.assertEqual([(r["rank"], r["course_id"], r["professor_id"], r["section_id"]) for r in rows],
                         [(1, 103, 17, 2), (2, 104, 18, 1), (3, 101, 15, 1), (4, 103, 17, 1), (5, 102, 16, 1)])
        for row, score in zip(rows, (79, 60, 50, 47.5, 125 / 3)):
            self.assertAlmostEqual(row["match_score"], score)
        self.assertIn("학습 부담", rows[0]["reason"])
        self.assertEqual(rows[0]["cautions"], [])
        self.assertEqual(sum("후기" in warning for warning in rows[2]["cautions"]), 2)

    def test_penalty_cap(self):
        codes = ["PRESENTATION", "TEAM_PROJECT", "WEEKLY_ASSIGNMENT", "EXAM_HEAVY", "STRICT_ATTENDANCE"]

        def section_one(items):
            return next(r for r in self.ranked(items) if r["course_id"] == 103 and r["section_id"] == 1)

        penalized = section_one(codes)
        self.assertEqual(section_one([])["match_score"] - penalized["match_score"], 30)
        self.assertEqual(sum("후기" in warning for warning in penalized["cautions"]), 5)
