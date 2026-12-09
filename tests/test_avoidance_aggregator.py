import unittest

from review_analysis.avoidance_aggregator import aggregate_avoidance_counts


def f(name, status="present", frequency="unknown"):
    return {
        "feature": name,
        "status": status,
        "frequency": frequency
    }


class AvoidanceTests(unittest.TestCase):

    def test_positive_and_duplicate(self):
        data = {"r1": {"features": [
            f("presentation", frequency="high"),
            f("presentation_repeated"),
            f("team_project"),
            f("group_assignment"),
            f("assignment_regular"),
            f("exam_heavy"),
            f("attendance_strict")
        ]}}
        result = aggregate_avoidance_counts(["r1", "r1"], data)
        self.assertTrue(all(v == 1 for v in result.values()))

    def test_explicit_absence(self):
        data = {"r1": {"features": [
            f("presentation", "absent"),
            f("team_project", "absent"),
            f("group_assignment", "absent"),
            f("assignment_regular", "absent"),
            f("exam", "absent"),
            f("attendance_strict", "absent")
        ]}}
        result = aggregate_avoidance_counts(["r1"], data)
        self.assertTrue(all(v == 0 for v in result.values()))

    def test_unknown(self):
        result = aggregate_avoidance_counts(
            ["r1"], {"r1": {"features": []}}
        )
        self.assertTrue(all(v is None for v in result.values()))

    def test_unrelated_features(self):
        data = {"r1": {"features": [
            f("discussion", frequency="high"),
            f("group_activity"),
            f("exam_difficulty"),
            f("presentation"),
            f("individual_assignment")
        ]}}
        result = aggregate_avoidance_counts(["r1"], data)
        self.assertTrue(all(v is None for v in result.values()))


if __name__ == "__main__":
    unittest.main()
