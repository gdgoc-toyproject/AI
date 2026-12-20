
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from review_analysis.course_review_aggregator import aggregate_reviews


# 1. 테스트 리뷰 데이터
reviews = [
    {
        "review_id": "review_001",
        "course_id": 101,
        "section_id": 1,
        "professor_id": 15
    },
    {
        "review_id": "review_002",
        "course_id": 101,
        "section_id": None,
        "professor_id": 15
    }
]


# 2. 테스트 AI 분석 결과
analysis_result = {
    "results": [
        {
            "review_id": "review_001",
            "features": [
                {
                    "category": "instructor",
                    "feature": "question_response",
                    "status": "present",
                    "frequency": "unknown",
                    "value": "active",
                    "count": None,
                    "evidence": "질문에 적극적으로 답변해 주시고"
                },
                {
                    "category": "participation",
                    "feature": "presentation",
                    "status": "present",
                    "frequency": "unknown",
                    "value": "individual",
                    "count": None,
                    "evidence": "개인 발표가 있어요."
                }
            ]
        },
        {
            "review_id": "review_002",
            "features": [
                {
                    "category": "assessment",
                    "feature": "exam_difficulty",
                    "status": "present",
                    "frequency": "unknown",
                    "value": "hard",
                    "count": None,
                    "evidence": "시험 난이도가 높고"
                },
                {
                    "category": "difficulty",
                    "feature": "workload",
                    "status": "present",
                    "frequency": "unknown",
                    "value": "high",
                    "count": None,
                    "evidence": "과제량도 많은 편입니다."
                }
            ]
        }
    ]
}


# 3. 집계 실행
result = aggregate_reviews(reviews, analysis_result)


# 4. 결과 출력
print("========== 집계 결과 ==========")
print(json.dumps(result, ensure_ascii=False, indent=4))


# 5. 기본 검증
course_result = next(
    item for item in result["results"]
    if item["analysis_scope"] == "course"
)

section_result = next(
    item for item in result["results"]
    if item["analysis_scope"] == "section"
)

assert course_result["review_count"] == 2
assert course_result["analyzed_review_count"] == 2

assert section_result["review_count"] == 1
assert section_result["analyzed_review_count"] == 1

assert "workload" in course_result["features"]
assert "workload" not in section_result["features"]

assert section_result["features"]["presentation"]["mention_count"] == 1

print("\n모든 집계 테스트를 통과했습니다.")
