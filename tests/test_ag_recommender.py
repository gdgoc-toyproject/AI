import unittest
from pathlib import Path

from recommendation import recommend_ag
from recommendation.course_features import load_course_features
from recommendation.survey_scoring import DIMENSIONS, score_importance, score_preferences


def _section(section_id, scores, *, course_id=101, professor_id=15, flagged=False):
    return {
        "analysis_scope": "section",
        "course_id": course_id,
        "section_id": section_id,
        "professor_id": professor_id,
        "scores": scores,
        "insufficient_data": flagged,
    }


class AGRecommenderTests(unittest.TestCase):
    def setUp(self):
        self.student = dict.fromkeys(DIMENSIONS, 1)
        self.weights = dict.fromkeys(DIMENSIONS, 1)

    def test_perfect_match_and_mismatch(self):
        matching = _section(2, self.student.copy())
        opposite = _section(1, dict.fromkeys(DIMENSIONS, 5))
        result = recommend_ag(self.student, self.weights, [opposite, matching])
        best, worst = result["recommendations"]
        self.assertEqual((best["section_id"], best["rank"], best["match_score"]), (2, 1, 100))
        self.assertEqual((worst["section_id"], worst["rank"], worst["match_score"]), (1, 2, 0))
        self.assertEqual(best["data_coverage"], 1)
        self.assertEqual(worst["dimension_scores"], dict.fromkeys(DIMENSIONS, 0))

    def test_weights_change_scores_and_rank(self):
        first = _section(1, dict.fromkeys(DIMENSIONS, 1) | {"B": 5})
        second = _section(2, dict.fromkeys(DIMENSIONS, 1) | {"A": 5})
        for favored, preferred_id in (("A", 1), ("B", 2)):
            with self.subTest(favored=favored):
                weights = dict(self.weights, **{favored: 5})
                best, worst = recommend_ag(self.student, weights, [first, second])["recommendations"]
                self.assertEqual(best["section_id"], preferred_id)
                self.assertAlmostEqual(best["match_score"], 1000 / 11)
                self.assertAlmostEqual(worst["match_score"], 600 / 11)

    def test_missing_dimensions_and_all_missing(self):
        missing = dict.fromkeys(DIMENSIONS)
        partial = _section(1, dict(missing, A=1, B=5))
        partial["dimensions"] = {"C": {"score_unavailable_reason": "no_mapped_feature_statistics"}}
        empty = _section(2, missing)
        result = recommend_ag(self.student, dict(self.weights, A=3), [partial, empty])
        ranked, = result["recommendations"]
        unranked, = result["insufficient_data"]
        self.assertEqual(ranked["match_score"], 75)
        self.assertAlmostEqual(ranked["data_coverage"], 4 / 9)
        self.assertEqual(ranked["dimension_scores"], {"A": 100, "B": 0})
        self.assertEqual(set(ranked["missing_reasons"]), set("CDEFG"))
        self.assertEqual(ranked["missing_reasons"]["C"], "no_mapped_feature_statistics")
        self.assertEqual(ranked["missing_reasons"]["D"], "missing_course_score")
        self.assertIsNone(unranked["match_score"])
        self.assertIsNone(unranked["rank"])
        self.assertEqual(unranked["data_coverage"], 0)
        self.assertEqual(unranked["score_unavailable_reason"], "no_comparable_dimensions")

    def test_flagged_section_is_unranked_even_with_usable_scores(self):
        candidate = _section(1, self.student.copy(), flagged=True)
        result = recommend_ag(self.student, self.weights, [candidate])
        self.assertEqual(result["recommendations"], [])
        section, = result["insufficient_data"]
        self.assertEqual(
            (section["analysis_scope"], section["course_id"], section["section_id"], section["professor_id"]),
            ("section", 101, 1, 15),
        )
        self.assertTrue(section["insufficient_data"])
        self.assertIsNone(section["match_score"])
        self.assertIsNone(section["rank"])
        self.assertEqual(section["dimension_scores"], {})
        self.assertEqual(section["score_unavailable_reason"], "section_insufficient_data")

    def test_ties_use_coverage_then_ids_and_are_stable(self):
        partial = _section(1, dict.fromkeys(DIMENSIONS) | {"A": 1}, course_id=100)
        text_id = _section("1", self.student.copy())
        second_section = _section(2, self.student.copy())
        later_professor = _section(1, self.student.copy(), professor_id=20)
        first_section = _section(1, self.student.copy())
        other_course = _section(3, self.student.copy(), course_id=100)
        same_id_a = _section(1, dict.fromkeys(DIMENSIONS, 2))
        same_id_b = _section(1, dict.fromkeys(DIMENSIONS, 2))
        same_id_a["scores"].update(A=1, B=3)
        same_id_b["scores"].update(A=3, B=1)
        candidates = [partial, text_id, second_section, later_professor, first_section, other_course,
                      same_id_b, same_id_a]
        ranked = recommend_ag(self.student, self.weights, candidates)["recommendations"]
        self.assertEqual(
            [(row["course_id"], row["section_id"], row["professor_id"]) for row in ranked],
            [(100, 3, 15), (101, 1, 15), (101, 1, 20), (101, 2, 15), (101, "1", 15),
             (100, 1, 15), (101, 1, 15), (101, 1, 15)],
        )
        self.assertEqual([row["rank"] for row in ranked], list(range(1, 9)))
        self.assertEqual([row["dimension_scores"]["A"] for row in ranked[-2:]], [50, 100])

    def test_survey_and_real_nlp_sample_integration(self):
        sample = Path(__file__).resolve().parents[1] / "data" / "samples" / "nlp_response.json"
        converted = load_course_features(sample)
        student = score_preferences({
            f"{dimension}{number}": 3 for dimension in DIMENSIONS for number in range(1, 5)
        })
        weights = score_importance({f"W-{dimension}": 1 for dimension in DIMENSIONS})
        result = recommend_ag(student, weights, converted["preferred_results"])
        course, = result["recommendations"]
        self.assertEqual(result["insufficient_data"], [])
        result = recommend_ag(student, weights, converted["section_results"])
        self.assertEqual(result["recommendations"], [])
        section, = result["insufficient_data"]
        self.assertEqual(section["score_unavailable_reason"], "section_insufficient_data")
        self.assertEqual((course["analysis_scope"], course["section_id"]), ("course", None))
        self.assertAlmostEqual(course["data_coverage"], 4 / 7)
        self.assertAlmostEqual(course["match_score"], 775 / 12)

    def test_invalid_scores_are_rejected(self):
        candidate = _section(1, self.student.copy())
        for invalid in (0, 6, True, "3", None, float("nan"), float("inf")):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    recommend_ag(dict(self.student, A=invalid), self.weights, [candidate])
                with self.assertRaises(ValueError):
                    recommend_ag(self.student, dict(self.weights, A=invalid), [candidate])
        with self.assertRaises(ValueError):
            recommend_ag(self.student, self.weights, [_section(1, {"A": 1})])
        with self.assertRaises(ValueError):
            recommend_ag(self.student, self.weights, [_section(1, dict(self.student, A=6))])

    def test_explanations_use_only_compared_dimensions_and_prioritize_importance(self):
        weights = dict(zip(DIMENSIONS, (1, 5, 4, 5, 3, 2, 5)))
        for course_score, field, other in (
            (1, "recommendation_reason", "cautions"),
            (5, "cautions", "recommendation_reason"),
        ):
            scores = dict.fromkeys(DIMENSIONS, course_score) | {"D": None}
            candidate = _section(1, scores)
            candidate["unscoped_evidence"] = ["인용하면 안 되는 리뷰"]
            ranked, = recommend_ag(self.student, weights, [candidate])["recommendations"]
            if course_score == 1:
                self.assertEqual(ranked[field], [
                    "협업 활동이 없는 수업, 자유로운 수업 운영 방식과 시험 중심의 평가 방식이 나의 학습 성향과 잘 맞아요."
                ])
                self.assertEqual(ranked[other], [])
            else:
                self.assertEqual([s.split(" 면에서")[0] for s in ranked[field]],
                                 ["협업 방식", "수업 운영 방식", "평가 방식"])
                self.assertNotIn("잘 맞아요", ranked[other][0])
            self.assertTrue(all("인용하면 안 되는 리뷰" not in reason for reason in ranked[field]))
        omitted = _section(2, self.student, flagged=True)
        row, = recommend_ag(self.student, self.weights, [omitted])["insufficient_data"]
        self.assertEqual((row["recommendation_reason"], row["cautions"]), ([], []))

    def test_explanation_thresholds(self):
        candidate = _section(1, dict.fromkeys(DIMENSIONS) | {"A": 1.8, "B": 3, "C": 3.01})
        ranked, = recommend_ag(self.student, self.weights, [candidate])["recommendations"]
        self.assertEqual(ranked["recommendation_reason"], ["발표·토론이 나의 학습 성향과 잘 맞아요."])
        self.assertEqual(ranked["cautions"], ["평가 방식 면에서 내 학습 성향과 차이가 커요."])

    def test_display_labels_and_precision(self):
        labels = ("발표·토론", "협업 방식", "평가 방식", "이론·실습 방식", "교수자 소통", "학습 부담", "수업 운영 방식")
        for code, label in zip("ABCDEFG", labels):
            for score, fit in ((1, "100.00"), (1.2, "95.00"), (1.5, "87.50"), (1.033332, "99.17"), (3.5, "37.50")):
                with self.subTest(code=code, score=score):
                    scores = dict.fromkeys(DIMENSIONS) | {code: score}
                    row, = recommend_ag(self.student, self.weights, [_section(1, scores)])["recommendations"]
                    self.assertEqual(f"{row['dimension_scores'][code]:.2f}", fit)
                    reason, = row["recommendation_reason"]
                    self.assertNotRegex(reason, r"[0-9]")
                    if score == 3.5:
                        self.assertEqual(row["cautions"], [f"{label} 면에서 내 학습 성향과 차이가 커요."])
                    else:
                        self.assertIn("잘 맞아요", reason)

    def test_neutral_reason_only_mentions_known_dimension(self):
        for score in (2, 3, 5):
            scores = dict.fromkeys(DIMENSIONS) | {"C": score}
            row, = recommend_ag(self.student, self.weights, [_section(1, scores)])["recommendations"]
            self.assertEqual(row["recommendation_reason"],
                             ["강의 후기에서 확인된 평가 방식 항목을 내 설문 응답과 비교했어요."])

    def test_directional_reason_uses_course_and_student_scores(self):
        for score, phrase in ((1, "이론 중심"), (5, "실습 중심")):
            scores = dict.fromkeys(DIMENSIONS) | {"D": score}
            student = dict(self.student, D=score)
            row, = recommend_ag(student, self.weights, [_section(1, scores)])["recommendations"]
            self.assertIn(phrase, row["recommendation_reason"][0])

    def test_avoid_selection_validation_and_default_policy(self):
        catalog = ["one", "two", "three", "four", "five"]
        candidate = _section(1, self.student)
        baseline = recommend_ag(self.student, self.weights, [candidate])
        for items in ([], ["없음"], catalog):
            with self.subTest(items=items):
                self.assertEqual(
                    recommend_ag(self.student, self.weights, [candidate], avoid_items=items, avoid_catalog=catalog),
                    baseline,
                )
        for items in (["없음", "one"], ["one", "one"], ["unknown"], "one", [1]):
            with self.subTest(items=items), self.assertRaises(ValueError):
                recommend_ag(self.student, self.weights, [candidate], avoid_items=items, avoid_catalog=catalog)
        for invalid in (catalog[:4], ["one"] * 5, catalog[:4] + ["없음"]):
            with self.subTest(catalog=invalid), self.assertRaises(ValueError):
                recommend_ag(self.student, self.weights, [candidate], avoid_catalog=invalid)
        with self.assertRaises(ValueError):
            recommend_ag(self.student, self.weights, [candidate], avoid_items=["one"])

    def test_explicit_avoid_policy_traces_exclusion_and_reorders_penalties(self):
        catalog = ["one", "two", "three", "four", "five"]
        policy = {
            "one": {"dimension": "A", "min_score": 4, "action": "exclude"},
            "two": {"dimension": "B", "max_score": 1, "action": "penalty", "points": 25},
        }
        candidates = [
            _section(1, dict(self.student, A=4)),
            _section(2, self.student),
            _section(3, dict(self.student, B=2)),
            _section(4, dict(self.student, A=None, B=None)),
        ]
        result = recommend_ag(
            self.student, self.weights, candidates,
            avoid_items=["one", "two"], avoid_catalog=catalog, avoid_policy=policy,
        )
        self.assertEqual([row["section_id"] for row in result["recommendations"]], [4, 3, 2])
        self.assertEqual(result["recommendations"][0]["avoid_matches"], [])
        penalized = result["recommendations"][-1]
        self.assertEqual(penalized["match_score"], 75)
        self.assertEqual(penalized["data_coverage"], 1)
        self.assertEqual(penalized["avoid_matches"][0]["penalty_points"], 25)
        excluded, = result["excluded"]
        self.assertEqual(excluded["section_id"], 1)
        self.assertEqual(excluded["score_unavailable_reason"], "excluded_by_avoid_policy")
        self.assertEqual(excluded["avoid_matches"][0]["item"], "one")
        self.assertIsNone(excluded["rank"])
        self.assertIsNone(excluded["match_score"])
        with self.assertRaises(ValueError):
            recommend_ag(self.student, self.weights, [], avoid_catalog=catalog,
                         avoid_policy={"two": dict(policy["two"], points=-1)})

    def test_top_n_limits_ranked_results_only(self):
        candidates = [
            _section(1, dict(self.student, A=2)),
            _section(2, self.student),
            _section(3, self.student, flagged=True),
        ]
        ranked = recommend_ag(self.student, self.weights, candidates, top_n=1)
        self.assertEqual([(row["section_id"], row["rank"]) for row in ranked["recommendations"]], [(2, 1)])
        self.assertEqual(len(ranked["insufficient_data"]), 1)
        self.assertEqual(recommend_ag(self.student, self.weights, candidates, top_n=0)["recommendations"], [])
        for invalid in (True, -1, 1.0, "1"):
            with self.subTest(top_n=invalid), self.assertRaises(ValueError):
                recommend_ag(self.student, self.weights, candidates, top_n=invalid)
