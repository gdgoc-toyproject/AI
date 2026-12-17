"""Rank course and section aggregates against A–G student preferences."""

from collections.abc import Mapping
from fractions import Fraction

from .survey_scoring import DIMENSIONS, validate_avoid_items


NO_AVOID_ITEM = "없음"
REASON_THRESHOLD = 80
CAUTION_THRESHOLD = 50
MAX_EXPLANATIONS = 3
DIMENSION_LABELS = {
    "A": "발표·토론",
    "B": "협업 방식",
    "C": "평가 방식",
    "D": "이론·실습 방식",
    "E": "교수자 소통",
    "F": "학습 부담",
    "G": "수업 운영 방식",
}
AVOIDANCE_LABELS = {
    "PRESENTATION": "발표",
    "TEAM_PROJECT": "팀 프로젝트",
    "WEEKLY_ASSIGNMENT": "주기적 과제",
    "EXAM_HEAVY": "시험 부담",
    "STRICT_ATTENDANCE": "엄격한 출석 관리",
}
MAX_AVOIDANCE_PENALTY = 30


def _ratings(values, label, *, nullable=False):
    if not isinstance(values, Mapping) or values.keys() != set(DIMENSIONS):
        raise ValueError(f"{label} must contain exactly the A–G keys")
    ratings = {}
    for dimension in DIMENSIONS:
        value = values[dimension]
        if nullable and value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 1 <= value <= 5:
            raise ValueError(f"{label}.{dimension} must be a number from 1 to 5")
        ratings[dimension] = Fraction(str(value))
    return ratings


def _identity(candidate):
    scope = candidate.get("analysis_scope")
    if scope not in ("course", "section"):
        raise ValueError("analysis_scope must be course or section")
    identity = {"analysis_scope": scope}
    for key in ("course_id", "section_id", "professor_id"):
        if key == "professor_id" and candidate.get(key) is None:
            identity[key] = None
            continue
        if key not in candidate:
            raise ValueError(f"candidate.{key} is missing")
        value = candidate[key]
        if key == "section_id" and scope == "course":
            if value is not None:
                raise ValueError("course scope requires a null section_id")
        elif isinstance(value, bool) or not isinstance(value, (int, str)):
            raise ValueError(f"candidate.{key} must be an integer or a string")
        identity[key] = value
    return identity


def _missing_reasons(candidate, scores):
    details = candidate.get("dimensions", {})
    if not isinstance(details, Mapping):
        raise ValueError("candidate.dimensions must be a mapping")
    reasons = {}
    for dimension in DIMENSIONS:
        if dimension not in scores:
            detail = details.get(dimension, {})
            if not isinstance(detail, Mapping):
                raise ValueError(f"candidate.dimensions.{dimension} must be a mapping")
            reason = detail.get("score_unavailable_reason")
            reasons[dimension] = reason if isinstance(reason, str) and reason else "missing_course_score"
    return reasons


def _id_key(value):
    if value is None:
        return (0, 0)
    if isinstance(value, int):
        return (1, value)
    return (2, value)


def _rank_key(result):
    return (
        -result["match_score"],
        -result["data_coverage"],
        _id_key(result["course_id"]),
        _id_key(result["section_id"]),
        _id_key(result["professor_id"]),
    )


def _avoid_selection(items, catalog):
    if catalog is None:
        allowed = set()
    else:
        if not isinstance(catalog, (list, tuple)):
            raise ValueError("avoid_catalog must contain five option IDs")
        if any(not isinstance(item, str) or not item.strip() or item == NO_AVOID_ITEM for item in catalog):
            raise ValueError("avoid_catalog must contain non-blank option IDs distinct from 없음")
        allowed = set(catalog)
        if len(catalog) != 5 or len(allowed) != 5:
            raise ValueError("avoid_catalog must contain five distinct option IDs")
    items = [] if items is None else items
    validate_avoid_items(items, allowed | {NO_AVOID_ITEM})
    if len(set(items)) != len(items) or (NO_AVOID_ITEM in items and len(items) > 1):
        raise ValueError("avoid items cannot repeat or combine 없음 with another item")
    return [item for item in items if item != NO_AVOID_ITEM], allowed


def _policy_number(value, lower, upper, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not lower <= value <= upper:
        raise ValueError(f"{label} must be a number from {lower} to {upper}")
    return Fraction(str(value))


def _avoid_rules(policy, catalog):
    if policy is None:
        return {}
    if not isinstance(policy, Mapping):
        raise ValueError("avoid_policy must be a mapping")
    rules = {}
    for item, rule in policy.items():
        if item not in catalog or not isinstance(rule, Mapping):
            raise ValueError("avoid_policy must map catalog option IDs to rules")
        dimension = rule.get("dimension")
        action = rule.get("action")
        if dimension not in tuple(DIMENSIONS) or action not in ("exclude", "penalty"):
            raise ValueError("avoid rule requires an A–G dimension and an exclude or penalty action")
        if "min_score" not in rule and "max_score" not in rule:
            raise ValueError("avoid rule requires min_score, max_score, or both")
        lower = _policy_number(rule.get("min_score", 1), 1, 5, "min_score")
        upper = _policy_number(rule.get("max_score", 5), 1, 5, "max_score")
        if lower > upper:
            raise ValueError("min_score cannot exceed max_score")
        points = _policy_number(rule.get("points"), 0, 100, "penalty points") if action == "penalty" else 0
        rules[item] = (dimension, action, lower, upper, points)
    return rules


def _avoid_effects(scores, selected_items, rules):
    matches = []
    penalty = Fraction(0)
    for item in selected_items:
        if item not in rules:
            continue
        dimension, action, lower, upper, points = rules[item]
        score = scores.get(dimension)
        if score is None or not lower <= score <= upper:
            continue
        matches.append({
            "item": item,
            "action": action,
            "dimension": dimension,
            "course_score": float(score),
            "min_score": float(lower),
            "max_score": float(upper),
            "penalty_points": float(points),
        })
        penalty += points
    return matches, penalty


# Name a specific direction only for unambiguous course endpoints.
# A, B, E and F combine multiple sources, so avoid assuming a specific activity.
COURSE_ENDPOINTS = {
    "A": ("발표·토론이 없는 수업", "발표나 토론이 잦은 수업"),
    "B": ("협업 활동이 없는 수업", "협업 활동이 잦은 수업"),
    "C": ("시험 중심의 평가 방식", "과제 중심의 평가 방식"),
    "D": ("이론 중심의 수업", "실습 중심의 수업"),
    "F": ("학습 부담이 적은 수업", "학습 부담이 큰 수업"),
    "G": ("자유로운 수업 운영 방식", "체계적인 수업 운영 방식"),
}

REVIEW_CAUTIONS = {
    "PRESENTATION": "발표 활동이 있다는 후기가 있어요.",
    "TEAM_PROJECT": "팀 프로젝트나 조별 과제가 있다는 후기가 있어요.",
    "WEEKLY_ASSIGNMENT": "과제가 정기적으로 나온다는 후기가 있어요.",
    "EXAM_HEAVY": "시험이 잦거나 비중이 높거나 부담이 크다는 후기가 있어요.",
    "STRICT_ATTENDANCE": "출석을 엄격하게 확인한다는 후기가 있어요.",
}


def _explanations(fits, importance, scores):
    # Fits are inserted in A–G order, so stable sorting resolves equal weights.
    ordered = sorted(fits, key=importance.__getitem__, reverse=True)
    matches = [d for d in ordered if fits[d] >= REASON_THRESHOLD][:MAX_EXPLANATIONS]
    if matches:
        subjects = []
        for d in matches:
            if d in COURSE_ENDPOINTS and scores[d] in (1, 5):
                subjects.append(COURSE_ENDPOINTS[d][0 if scores[d] == 1 else 1])
            else:
                subjects.append(DIMENSION_LABELS[d])
        # All subject templates end with a final consonant.
        subject = "과 ".join(subjects) if len(subjects) < 3 else f"{subjects[0]}, {subjects[1]}과 {subjects[2]}"
        reason = f"{subject}이 나의 학습 성향과 잘 맞아요."
    else:
        labels = ", ".join(DIMENSION_LABELS[d] for d in ordered[:MAX_EXPLANATIONS])
        reason = f"강의 후기에서 확인된 {labels} 항목을 내 설문 응답과 비교했어요."
    cautions = [
        f"{DIMENSION_LABELS[dimension]} 면에서 내 학습 성향과 차이가 커요."
        for dimension in ordered if fits[dimension] < CAUTION_THRESHOLD
    ]
    return [reason], cautions[:MAX_EXPLANATIONS]


def _review_penalty(counts, selected_items, cautions):
    total = Fraction(0)
    for item in selected_items:
        count = counts.get(item)
        if item not in AVOIDANCE_LABELS or not count:
            continue
        points = Fraction(15) if count >= 5 else Fraction(15, 2)
        total += points
        cautions.append(REVIEW_CAUTIONS[item])
    return min(total, MAX_AVOIDANCE_PENALTY)


def recommend_ag(
    student, weights, candidates, *, top_n=None, avoid_items=None, avoid_catalog=None, avoid_policy=None
):
    """Rank A–G candidates, including records from convert_nlp_response.

    Coverage is the fraction of total importance represented in the score.
    Flagged sections and candidates without usable dimensions are unranked.
    Pass five option IDs in avoid_catalog to enable specific selections.
    Rules match known course scores against inclusive min_score/max_score bounds.
    Without an explicit policy, supported avoidance codes use the NLP review counts.
    """
    student_scores = _ratings(student, "student")
    importance = _ratings(weights, "weights")
    total_weight = sum(importance.values())
    if top_n is not None and (isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 0):
        raise ValueError("top_n must be a non-negative integer or None")
    selected_items, catalog = _avoid_selection(avoid_items, avoid_catalog)
    rules = _avoid_rules(avoid_policy, catalog)
    recommendations = []
    insufficient_data = []
    excluded = []
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            raise ValueError("each candidate must be a mapping")
        result = _identity(candidate)
        scores = _ratings(candidate.get("scores"), "candidate.scores", nullable=True)
        flagged = candidate.get("insufficient_data", False)
        if not isinstance(flagged, bool):
            raise ValueError("candidate.insufficient_data must be a boolean")
        missing_reasons = _missing_reasons(candidate, scores)
        result.update(
            insufficient_data=flagged,
            match_score=None,
            rank=None,
            data_coverage=0.0,
            dimension_scores={},
            missing_reasons=missing_reasons,
            score_unavailable_reason=None,
            recommendation_reason=[],
            cautions=[],
            avoid_matches=[],
        )
        if result["analysis_scope"] == "section" and flagged:
            result["score_unavailable_reason"] = "section_insufficient_data"
        elif not scores:
            result["score_unavailable_reason"] = "no_comparable_dimensions"
        if result["score_unavailable_reason"] is not None:
            insufficient_data.append(result)
            continue

        fits = {
            dimension: 100 - 25 * abs(student_scores[dimension] - score)
            for dimension, score in scores.items()
        }
        compared_weight = sum(importance[dimension] for dimension in fits)
        weighted_fit = sum(fit * importance[dimension] for dimension, fit in fits.items())
        result["data_coverage"] = compared_weight / total_weight
        result["dimension_scores"] = {dimension: float(fit) for dimension, fit in fits.items()}
        result["recommendation_reason"], result["cautions"] = _explanations(fits, importance, scores)
        matches, penalty = _avoid_effects(scores, selected_items, rules)
        result["avoid_matches"] = matches
        if any(match["action"] == "exclude" for match in matches):
            result["score_unavailable_reason"] = "excluded_by_avoid_policy"
            result["data_coverage"] = float(result["data_coverage"])
            excluded.append(result)
            continue
        if selected_items and avoid_policy is None:
            penalty = _review_penalty(candidate.get("avoidance_counts", {}), selected_items, result["cautions"])
        result["match_score"] = max(Fraction(0), weighted_fit / compared_weight - penalty)
        recommendations.append(result)

    recommendations.sort(key=_rank_key)
    recommendations = recommendations[:top_n]
    for rank, result in enumerate(recommendations, start=1):
        result["rank"] = rank
        result["match_score"] = float(result["match_score"])
        result["data_coverage"] = float(result["data_coverage"])
    return {"recommendations": recommendations, "insufficient_data": insufficient_data, "excluded": excluded}
