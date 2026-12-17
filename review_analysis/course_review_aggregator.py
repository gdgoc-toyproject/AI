
from collections import Counter, defaultdict
from .avoidance_aggregator import aggregate_avoidance_counts


FREQUENCIES = ["high", "medium", "low", "unknown"]

SCORE_KEYS = ["A", "B", "C", "D", "E", "F", "G"]


def aggregate_feature_results(review_ids, analysis_by_review):
    """여러 리뷰의 분석 결과를 특성별로 집계한다."""

    feature_data = defaultdict(list)

    for review_id in review_ids:
        result = analysis_by_review.get(review_id)

        if result is None:
            continue

        seen_features = set()

        for feature in result.get("features", []):
            feature_name = feature["feature"]

            # 같은 리뷰 안의 동일 특성 중복 방지
            if feature_name in seen_features:
                continue

            seen_features.add(feature_name)
            feature_data[feature_name].append(feature)

    aggregated = {}

    for feature_name, items in feature_data.items():
        category = items[0]["category"]

        status_counts = Counter(
            item["status"] for item in items
        )

        frequency_counts = Counter(
            item["frequency"] for item in items
        )

        value_counts = Counter(
            item["value"]
            for item in items
            if item.get("value") is not None
        )

        aggregated[feature_name] = {
            "category": category,
            "mention_count": len(items),
            "present_count": status_counts.get("present", 0),
            "absent_count": status_counts.get("absent", 0),
            "frequency_distribution": {
                frequency: frequency_counts.get(frequency, 0)
                for frequency in FREQUENCIES
            },
            "value_distribution": dict(value_counts)
        }

    return aggregated


def aggregate_reviews(reviews, analysis_result):
    """
    리뷰별 AI 분석 결과를 과목 단위와 분반 단위로 집계한다.
    """

    # 리뷰 ID를 기준으로 AI 분석 결과 연결
    analysis_by_review = {
        item["review_id"]: item
        for item in analysis_result.get("results", [])
    }

    # 과목·교수자별 리뷰 그룹
    course_groups = defaultdict(list)

    # 과목·분반·교수자별 리뷰 그룹
    section_groups = defaultdict(list)

    for review in reviews:
        course_id = review["course_id"]
        section_id = review.get("section_id")

        # 기존 synthetic_reviews.json의 instructor_id도 호환
        professor_id = review.get(
            "professor_id",
            review.get("instructor_id")
        )

        course_key = (course_id, professor_id)
        course_groups[course_key].append(review)

        # 분반 정보가 있는 리뷰만 분반 단위 집계
        if section_id is not None:
            section_key = (
                course_id,
                section_id,
                professor_id
            )
            section_groups[section_key].append(review)

    results = []

    def make_result(group_reviews, scope, section_id=None):
        review_ids = [
            review["review_id"]
            for review in group_reviews
        ]

        analyzed_ids = [
            review_id
            for review_id in review_ids
            if review_id in analysis_by_review
        ]

        insufficient_data = (
            scope == "section" and len(analyzed_ids) <= 3
        )

        return {
            "analysis_scope": scope,
            "course_id": group_reviews[0]["course_id"],
            "section_id": section_id,
            "professor_id": group_reviews[0].get(
                "professor_id",
                group_reviews[0].get("instructor_id")
            ),
            "review_count": len(group_reviews),
            "analyzed_review_count": len(analyzed_ids),
            "insufficient_data": insufficient_data,
            "scores": {
                key: None for key in SCORE_KEYS
            },
            "avoidance_counts": aggregate_avoidance_counts(
                analyzed_ids,
                analysis_by_review
            ),
            "features": aggregate_feature_results(
                analyzed_ids,
                analysis_by_review
            )
        }

    # 과목 단위 집계
    for (course_id, professor_id), group_reviews in course_groups.items():
        results.append(
            make_result(group_reviews, "course")
        )

    # 분반 단위 집계
    for (
        course_id,
        section_id,
        professor_id
    ), group_reviews in section_groups.items():
        results.append(
            make_result(
                group_reviews,
                "section",
                section_id
            )
        )

    return {"results": results}
