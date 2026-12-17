"""Adapt NLP aggregates to the A–G course feature model."""

import json
import math
from copy import deepcopy


DIMENSION_FEATURES = {
    "A": (("participation", "presentation"), ("participation", "discussion")),
    "B": (
        ("collaboration", "team_project"),
        ("collaboration", "group_assignment"),
        ("collaboration", "group_activity"),
    ),
    "C": (("assessment", "assessment_style"),),
    "D": (("class_method", "class_style"),),
    "E": (("instructor", "question_response"), ("instructor", "feedback")),
    "F": (
        ("difficulty", "difficulty"),
        ("assessment", "exam_difficulty"),
        ("difficulty", "workload"),
        ("difficulty", "pace"),
    ),
    "G": (("class_method", "class_structure"),),
}

# MVP policies are keyed by dimension. A rule is used only with a source
# registered for that dimension in DIMENSION_FEATURES.
ACTIVITY_FREQUENCY_RULES = {"frequency_distribution": {"low": 2, "medium": 3, "high": 5}}
SCORE_RULES = {
    "C": {"value_distribution": {"exam": 1, "mixed": 3, "assignment": 5}},
    "D": {"value_distribution": {"theory": 1, "mixed": 3, "practice": 5}},
    "G": {"value_distribution": {"free": 1, "structured": 5}},
}

FEATURE_VALUES = {
    "question_response": {"insufficient": 1, "mixed": 3, "active": 5},
    "feedback": {"not_provided": 1, "mixed": 3, "provided": 5},
    "difficulty": {"easy": 1, "medium": 3, "mixed": 3, "hard": 5},
    "exam_difficulty": {"easy": 1, "medium": 3, "hard": 5},
    "workload": {"low": 1, "medium": 3, "high": 5},
    "pace": {"slow": 1, "medium": 3, "fast": 5},
}


def _field(record, key, types, path):
    if key not in record:
        raise ValueError(f"{path}.{key} is missing")
    value = record[key]
    if type(value) not in types:
        raise ValueError(f"{path}.{key} has an invalid type")
    return value


def _count(record, key, path):
    value = _field(record, key, (int,), path)
    if value < 0:
        raise ValueError(f"{path}.{key} must be non-negative")
    return value


def _index_evidence(reviews):
    index = {}
    review_ids = set()
    for review_index, review in enumerate(reviews):
        path = f"analysis_results[{review_index}]"
        if not isinstance(review, dict):
            raise ValueError(f"{path} must be an object")
        review_id = _field(review, "review_id", (str,), path)
        if review_id in review_ids:
            raise ValueError(f"{path}.review_id is duplicated")
        review_ids.add(review_id)
        features = _field(review, "features", (list,), path)
        for feature_index, feature in enumerate(features):
            feature_path = f"{path}.features[{feature_index}]"
            if not isinstance(feature, dict):
                raise ValueError(f"{feature_path} must be an object")
            category = _field(feature, "category", (str,), feature_path)
            name = _field(feature, "feature", (str,), feature_path)
            for key in ("status", "frequency"):
                _field(feature, key, (str,), feature_path)
            for key in ("value", "evidence"):
                _field(feature, key, (str, type(None)), feature_path)
            count = _field(feature, "count", (int, type(None)), feature_path)
            if count is not None and count < 0:
                raise ValueError(f"{feature_path}.count must be non-negative")
            index.setdefault((category, name), []).append({
                "review_id": review_id,
                "analysis_result_index": review_index,
                "feature_index": feature_index,
            })
    return index


def _validate_feature_stats(features, path):
    for name, stats in features.items():
        feature_path = f"{path}.{name}"
        if not isinstance(stats, dict):
            raise ValueError(f"{feature_path} must be an object")
        _field(stats, "category", (str,), feature_path)
        for key in ("mention_count", "present_count", "absent_count"):
            _count(stats, key, feature_path)
        for key in ("frequency_distribution", "value_distribution"):
            distribution = _field(stats, key, (dict,), feature_path)
            for label in distribution:
                if not isinstance(label, str):
                    raise ValueError(f"{feature_path}.{key} must have string keys")
                _count(distribution, label, f"{feature_path}.{key}")


def _score_evidence(features, sources, rules):
    evidence = []
    for name in sources:
        stats = features[name]
        for field, rule in rules.items():
            if field == "absent_count":
                counts = {"absent": stats[field]}
                points = {"absent": rule}
            else:
                counts = stats[field]
                points = rule
            for label, score in points.items():
                count = counts.get(label, 0)
                if count:
                    evidence.append({
                        "feature": name,
                        "field": field,
                        "label": label,
                        "count": count,
                        "score": score,
                    })
    return evidence


def _weighted_score(evidence):
    return sum(item["score"] * item["count"] for item in evidence) / sum(
        item["count"] for item in evidence
    )


def _activity_score(features, sources, expected_count):
    scored = []
    for name in sources:
        evidence = _score_evidence(features, (name,), ACTIVITY_FREQUENCY_RULES)
        if evidence:
            scored.append((_weighted_score(evidence), evidence))
    if scored:
        return max(scored, key=lambda item: item[0])

    # Absence has frequency "unknown" in the NLP contract. Use the status
    # counts to distinguish explicit absence from unresolved mentions.
    if len(sources) == expected_count and all(
        features[name]["present_count"] == 0
        and 0 < features[name]["absent_count"] == features[name]["mention_count"]
        for name in sources
    ):
        return 1, _score_evidence(features, sources, {"absent_count": 1})
    return None, []


def _convert_aggregate(aggregate, index):
    path = f"aggregated_results[{index}]"
    if not isinstance(aggregate, dict):
        raise ValueError(f"{path} must be an object")
    scope = _field(aggregate, "analysis_scope", (str,), path)
    if scope not in ("course", "section"):
        raise ValueError(f"{path}.analysis_scope must be course or section")
    section_types = (type(None),) if scope == "course" else (int,)
    result = {
        "analysis_scope": scope,
        "course_id": _field(aggregate, "course_id", (int,), path),
        "section_id": _field(aggregate, "section_id", section_types, path),
        "professor_id": (
            _field(aggregate, "professor_id", (int, type(None)), path) if "professor_id" in aggregate else None
        ),
        "review_count": _count(aggregate, "review_count", path),
        "analyzed_review_count": _count(aggregate, "analyzed_review_count", path),
        "insufficient_data": _field(aggregate, "insufficient_data", (bool,), path),
    }
    analyzed_count = result["analyzed_review_count"]
    if analyzed_count > result["review_count"]:
        raise ValueError(f"{path}.analyzed_review_count exceeds review_count")
    scores = _field(aggregate, "scores", (dict,), path)
    for dimension in DIMENSION_FEATURES:
        score = _field(scores, dimension, (int, float, type(None)), f"{path}.scores")
        if isinstance(score, float) and not math.isfinite(score):
            raise ValueError(f"{path}.scores.{dimension} must be finite")
    features = _field(aggregate, "features", (dict,), path)
    _validate_feature_stats(features, f"{path}.features")

    result["nlp_scores"] = deepcopy(scores)
    result["raw_features"] = deepcopy(features)
    if "avoidance_counts" in aggregate:
        counts = _field(aggregate, "avoidance_counts", (dict,), path)
        for code, count in counts.items():
            if count is not None:
                _count(counts, code, f"{path}.avoidance_counts")
        result["avoidance_counts"] = counts.copy()
    result["scores"] = dict.fromkeys(DIMENSION_FEATURES)
    result["dimensions"] = {}
    for dimension, source_features in DIMENSION_FEATURES.items():
        sources = {}
        for category, name in source_features:
            stats = features.get(name)
            if stats is None or stats["category"] != category:
                continue
            mentions = stats["mention_count"]
            sources[name] = {
                "mentions_per_review": mentions / result["review_count"] if result["review_count"] else None,
                "mentions_per_analyzed_review": mentions / analyzed_count if analyzed_count else None,
            }
        if result["insufficient_data"]:
            score, evidence = None, []
        elif dimension in ("A", "B"):
            score, evidence = _activity_score(features, sources, len(source_features))
        else:
            if dimension in ("E", "F"):
                evidence = []
                for name in sources:
                    rules = {"value_distribution": FEATURE_VALUES[name]}
                    evidence.extend(_score_evidence(features, (name,), rules))
            else:
                evidence = _score_evidence(features, sources, SCORE_RULES[dimension])
            score = _weighted_score(evidence) if evidence else None
        if result["insufficient_data"]:
            status = "insufficient_data"
            reason = "aggregate_flagged_insufficient_data"
        elif score is not None:
            result["scores"][dimension] = score
            status = "scored"
            reason = None
        elif sources:
            status = "conversion_rule_required"
            reason = "no_scorable_labels"
        else:
            status = "no_evidence"
            reason = "no_mapped_feature_statistics"
        result["dimensions"][dimension] = {
            "source_features": sources,
            "score_status": status,
            "score_unavailable_reason": reason,
            "score_evidence": evidence if status == "scored" else [],
        }
    return result


def convert_nlp_response(response):
    """Return aggregates, professor-scoped candidates and unscoped review evidence."""
    if not isinstance(response, dict):
        raise ValueError("NLP response must be an object")
    reviews = _field(response, "analysis_results", (list,), "response")
    aggregates = _field(response, "aggregated_results", (list,), "response")
    evidence_index = _index_evidence(reviews)
    converted = [_convert_aggregate(aggregate, index) for index, aggregate in enumerate(aggregates)]
    courses = [result for result in converted if result["analysis_scope"] == "course"]
    sections = [result for result in converted if result["analysis_scope"] == "section"]
    section_groups = {(row["course_id"], row["professor_id"]) for row in sections}
    preferred = [row for row in sections if not row["insufficient_data"]]
    # Keep unscorable sections for diagnostics, but they cannot replace a course.
    ranked_groups = {
        (row["course_id"], row["professor_id"]) for row in preferred
        if any(score is not None for score in row["scores"].values())
    }
    fallback_groups = section_groups - ranked_groups
    for course in courses:
        group = (course["course_id"], course["professor_id"])
        if group not in section_groups:
            preferred.append(course)
        elif group in fallback_groups and not course["insufficient_data"] and any(
            score is not None for score in course["scores"].values()
        ):
            preferred.append(course)
            fallback_groups.remove(group)
    return {
        "course_results": courses,
        "section_results": sections,
        "preferred_results": preferred,
        "analysis_results": deepcopy(reviews),
        # These references identify matching features anywhere in the response.
        # The sample has no link from review IDs to a specific aggregate.
        "unscoped_evidence": [
            {"category": category, "feature": feature, "references": references}
            for (category, feature), references in evidence_index.items()
        ],
    }


def load_course_features(path):
    """Load a UTF-8 JSON response and convert its aggregates."""
    with open(path, encoding="utf-8-sig") as response_file:
        return convert_nlp_response(json.load(response_file))
