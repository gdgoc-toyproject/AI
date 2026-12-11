AVOIDANCE_KEYS = (
    "PRESENTATION",
    "TEAM_PROJECT",
    "WEEKLY_ASSIGNMENT",
    "EXAM_HEAVY",
    "STRICT_ATTENDANCE",
)


def aggregate_avoidance_counts(review_ids, analysis_by_review):
    positive = {key: set() for key in AVOIDANCE_KEYS}
    negative = {key: set() for key in AVOIDANCE_KEYS}

    for review_id in set(review_ids):
        features = analysis_by_review.get(review_id, {}).get("features", [])

        def has(name, status="present"):
            return any(
                f["feature"] == name and f["status"] == status
                for f in features
            )

        repeated_presentation = any(
            f["feature"] == "presentation"
            and f["status"] == "present"
            and f.get("frequency") in ("high", "medium")
            for f in features
        )

        conditions = {
            "PRESENTATION": (
                repeated_presentation or has("presentation_repeated"),
                has("presentation", "absent") or has("presentation_repeated", "absent"),
            ),
            "TEAM_PROJECT": (
                has("team_project") or has("group_assignment"),
                has("team_project", "absent") and has("group_assignment", "absent"),
            ),
            "WEEKLY_ASSIGNMENT": (
                has("assignment_regular"),
                has("assignment_regular", "absent"),
            ),
            "EXAM_HEAVY": (
                has("exam_heavy"),
                has("exam_heavy", "absent") or has("exam", "absent"),
            ),
            "STRICT_ATTENDANCE": (
                has("attendance_strict"),
                has("attendance_strict", "absent"),
            ),
        }

        for key, (matched, excluded) in conditions.items():
            if matched:
                positive[key].add(review_id)
            elif excluded:
                negative[key].add(review_id)

    return {
        key: len(positive[key]) if positive[key]
        else 0 if negative[key] else None
        for key in AVOIDANCE_KEYS
    }
