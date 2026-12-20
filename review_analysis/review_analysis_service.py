import os
import json
from openai import OpenAI
from dotenv import load_dotenv
from .api_retry import call_api_with_retry as call_openai_with_retry
from .gemini_api import call_gemini_with_retry

load_dotenv()

PROVIDER = os.getenv("LLM_PROVIDER", "openai").strip().lower()

if PROVIDER == "gemini":
    client = None
    MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    call_api_with_retry = call_gemini_with_retry
elif PROVIDER == "openai":
    client = OpenAI(max_retries=0, timeout=60.0)
    MODEL = "gpt-6-luna"
    call_api_with_retry = call_openai_with_retry
else:
    raise ValueError(f"Unsupported LLM_PROVIDER: {PROVIDER}")

FEATURE_CATEGORY = {
    "presentation_repeated": "participation",
    "assignment_regular": "difficulty",
    "exam_heavy": "assessment",
    "attendance_strict": "class_method",
    "presentation": "participation",
    "discussion": "participation",
    "team_project": "collaboration",
    "group_assignment": "collaboration",
    "group_activity": "collaboration",
    "individual_assignment": "individual_learning",
    "assessment_style": "assessment",
    "exam": "assessment",
    "exam_difficulty": "assessment",
    "quiz": "assessment",
    "professor_kindness": "instructor",
    "student_care": "instructor",
    "question_response": "instructor",
    "feedback": "instructor",
    "class_style": "class_method",
    "class_structure": "class_method",
    "difficulty": "difficulty",
    "workload": "difficulty",
    "pace": "difficulty"
}

FEATURE_VALUES = {
    "presentation_repeated": [],
    "assignment_regular": [],
    "exam_heavy": [],
    "attendance_strict": [],
    "presentation": ["individual", "group"],
    "discussion": ["free", "topic", "debate"],
    "team_project": ["project"],
    "group_assignment": ["assignment"],
    "group_activity": ["practice", "activity"],
    "individual_assignment": ["report", "essay", "problem_solving", "research", "other"],
    "assessment_style": ["exam", "assignment", "mixed"],
    "exam": ["objective", "subjective", "essay", "practical"],
    "exam_difficulty": ["easy", "medium", "hard"],
    "quiz": ["online", "in_class", "pop_quiz"],
    "professor_kindness": ["kind", "unkind", "mixed"],
    "student_care": ["considerate", "insufficient", "mixed"],
    "question_response": ["active", "insufficient", "mixed"],
    "feedback": ["provided", "not_provided", "mixed"],
    "class_style": ["theory", "practice", "mixed"],
    "class_structure": ["free", "structured", "mixed"],
    "difficulty": ["easy", "medium", "hard", "mixed"],
    "workload": ["low", "medium", "high"],
    "pace": ["slow", "medium", "fast"]
}

ALL_VALUES = sorted({
    value
    for values in FEATURE_VALUES.values()
    for value in values
})

# --------------------------------
# 3. JSON Schema
# --------------------------------

schema = {
    "type": "object",
    "properties": {
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "review_id": {"type": "string"},
                    "features": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "category": {
                                    "type": "string",
                                    "enum": sorted(set(FEATURE_CATEGORY.values()))
                                },
                                "feature": {
                                    "type": "string",
                                    "enum": sorted(FEATURE_CATEGORY.keys())
                                },
                                "status": {
                                    "type": "string",
                                    "enum": ["present", "absent"]
                                },
                                "frequency": {
                                    "type": "string",
                                    "enum": ["high", "medium", "low", "unknown"]
                                },
                                "value": {
                                    "type": ["string", "null"],
                                    "enum": ALL_VALUES + [None]
                                },
                                "count": {"type": ["integer", "null"]},
                                "evidence": {"type": "string"}
                            },
                            "required": [
                                "category", "feature", "status",
                                "frequency", "value", "count", "evidence"
                            ],
                            "additionalProperties": False
                        }
                    }
                },
                "required": ["review_id", "features"],
                "additionalProperties": False
            }
        }
    },
    "required": ["results"],
    "additionalProperties": False
}

instructions = """
- 너는 대학 강의 평가 분석 전문가다.
- 각 리뷰에서 실제로 언급된 강의 운영 특성만 추출한다.

[공통 규칙]
- evidence는 원문에서 연속된 문자열을 그대로 복사한다. 떨어진 문구를 합치거나 단어를 추가·변경하지 않는다.
1. 리뷰에 명시된 정보만 추출한다. 추측하지 않는다.
2. 언급되지 않은 특성은 결과에 넣지 않는다.
3. 명시적 부정과 이중 부정을 문맥에 맞게 해석한다.
4. 한 리뷰에서 여러 특성을 각각 추출할 수 있다.
5. evidence에는 원문에 실제로 있는 근거 문구를 그대로 기록한다.
6. count는 횟수가 숫자 또는 명확한 횟수 표현으로 제시된 경우에만 기록한다.
7. status가 absent이면 frequency는 unknown, value와 count는 null이다.
8. evidence에는 해당 특성의 존재, 부재, 빈도 또는 판단값을 뒷받침하는 표현까지 포함한다.
9. 부재를 추출할 때는 부정 표현을 생략하지 않는다.

[빈도 기준]
- 발표, 토론, 조별 활동 등 특정 활동을 '자주 진행한다'고 명시하면 frequency=high로 추출한다.
- 활동 유형을 알 수 없더라도 명확한 빈도 정보는 반드시 반영한다.
- high: 매주, 매 수업처럼 반복 빈도가 명확히 높거나 '자주 진행한다'처럼 높은 빈도가 명시된 경우
- medium: 격주, 월 1~2회처럼 중간 빈도가 명확한 경우
- low: 학기 중 1~2회처럼 횟수가 명확히 적은 경우
- unknown: 빈도를 판단할 근거가 부족하거나 모호한 경우
- '가끔', '종종', '자주 하지는 않는다'만으로는 low라고 단정하지 말고 unknown으로 둔다.
- '학기 말', '중간에'는 시점이지 빈도가 아니다. 단, '학기 말에 한 번'처럼 횟수가 명시되면 count=1, frequency=low로 처리한다.

[특성 구분]
- presentation: 발표
  - '개인 발표'처럼 발표 주체가 명시되면 value=individual로 추출한다.
  - '조별 발표' 또는 '팀 발표'처럼 명시되면 value=group으로 추출한다.
- discussion: 토론. '조별 토론'만으로 free/topic/debate 유형을 추측하지 말고 value=null로 둔다.
  - 토론 주제나 진행 방식을 언급한 것만으로 discussion을 추출하지 않는다.
  - 실제 토론 활동이 진행된다는 사실이 명시된 경우에만 discussion을 추출한다.
  - 수업 운영 방식의 자유로움과 실제 토론 활동 여부를 구분한다.
- team_project: 팀 프로젝트. 존재가 명확하면 value=project로 추출한다.
- group_assignment: 조별 과제. value=assignment로 추출한다.
- individual_assignment: category=individual_learning, 개인 과제
  - 개인 보고서는 value=report로 추출한다.
  - 유형이 구체적으로 명시되지 않은 일반 개인 과제는 value=other로 추출한다.
  - 평가 방식(assessment)이 아닌 개인 학습 활동(individual_learning)으로 분류한다.
  - 조별 과제와 혼동하지 않는다.
- group_activity: category=collaboration, 조별 실습·조별 활동
  - 조별 실습이나 조별 활동이 명시되면 value=activity로 추출한다.
  - '조별 실습'은 group_activity로, 실습 중심의 수업 방식은 class_style의 practice로 분류한다.
  - value는 activity만 사용하며 practical은 사용하지 않는다.
- feedback: category=instructor, 교수자의 과제·학습 피드백
  - 피드백 제공은 평가 방식(assessment)이 아닌 교수자의 지도 및 소통 특성이다.
  - 제공 사실이 명시되면 value=provided로 추출한다.
  - 제공하지 않는다고 명시되면 value=not_provided로 추출한다.
  - 피드백 제공 여부에 대한 평가가 명시되면 status=present로 처리한다.
  - 피드백 미제공도 status=present, value=not_provided로 기록한다.
  - 제공 여부 자체가 혼재된 경우에만 value=mixed로 추출한다.
  - 피드백의 구체성이나 상세함이 부족하다는 이유만으로 mixed로 분류하지 않는다.
- difficulty: 강의 전반의 난이도
  - 쉽다고 명시되면 value=easy로 추출한다.
  - 어렵다고 명시되면 value=hard로 추출한다.
  - 쉬운 부분과 어려운 부분이 함께 언급되면 value=mixed로 추출한다.
  - 과제 부담 및 시험 난이도와 구분한다.
- assessment_style: 성적 평가 방식의 중심성
  - 시험 또는 퀴즈 중심 평가가 명확하면 value=exam으로 추출한다.
  - 과제, 보고서 등 과제형 평가 중심이 명확하면 value=assignment로 추출한다.
  - 발표와 팀 프로젝트는 실제 성적 평가에 반영된다는 근거가 있을 때 과제형 평가에 포함한다.
  - 시험형 평가와 과제형 평가의 비중이 비슷하다고 명시되면 value=mixed로 추출한다.
  - 시험과 과제가 모두 존재한다는 사실만으로 mixed라고 판단하지 않는다.
  - 시험 난이도, 과제량, 활동 빈도만으로 평가 중심성을 추측하지 않는다.
  - 평가 중심성이 명확하지 않으면 해당 특성을 추출하지 않는다.
  - status=present, frequency=unknown, count=null로 처리한다.
  - evidence에는 평가 중심성을 판단할 수 있는 원문 근거를 포함한다.
- exam: 시험의 존재 및 유형
  - 시험의 존재가 명시되면 exam present를 추출한다.
  - 시험이 없다고 명시되면 exam absent로 추출한다.
- exam_difficulty: category=assessment, 시험 자체의 난이도
  - 쉽다고 명시되면 value=easy로 추출한다.
  - 보통이라고 명시되면 value=medium으로 추출한다.
  - 어렵다고 명시되면 value=hard로 추출한다.
- quiz: 퀴즈. 시험과 구분한다.
- workload: category=difficulty, 과제량
  - 과제의 양이나 개수가 많거나 적다고 명시된 경우에만 추출한다.
  - 과제의 난이도, 요구 수준, 부담감만 언급된 경우에는 추출하지 않는다.
  - 과제량이 많으면 value=high, 적으면 value=low로 추출한다.
- pace: 진도 속도
- class_style: 이론 중심은 value=theory, 실습 중심은 value=practice, 이론과 실습 병행은 value=mixed로 추출한다. practical은 사용하지 않는다.
- professor_kindness: 교수자의 친절도
- student_care: 학생의 상황 및 의견에 대한 배려
  - 학생의 개인 사정을 배려하거나 의견을 적극적으로 반영하면 value=considerate로 추출한다.
  - 학생의 상황을 배려하지 않거나 의견을 반영하지 않는다고 명시되면 value=insufficient로 추출한다.
  - 긍정적 사례와 부정적 사례가 함께 언급되면 value=mixed로 추출한다.
- question_response: 질문에 대한 응답
  - value=active: 응답이 적극적이거나 충분하다고 명시된 경우
  - value=insufficient: 응답하지 않거나 답변이 부족하다고 명시된 경우
  - 질문 응답에 대한 평가가 명시되면 status=present로 처리한다.
  - 질문에 응답하지 않는 경우도 status=present, value=insufficient로 기록한다.
  - value=mixed: 적극적인 응답과 부족한 응답이 함께 언급된 경우
  - 단순히 답변이 제공되었다는 사실만으로 active라고 판단하지 않는다.
- class_structure: 수업 운영 구조
  - class_structure의 frequency는 수업 운영 구조 자체의 발생 빈도를 의미하지 않는다.
  - '매주 정해진 순서'처럼 수업 진행 주기만 언급된 경우 frequency=unknown으로 둔다.
  - value=free: 자유로운 토론·참여·수업 진행 방식이 명시된 경우
  - value=structured: 정해진 순서·체계적인 진행·명확한 수업 구조가 명시된 경우
  - value=mixed: 자유로운 방식과 체계적인 방식이 함께 언급된 경우
  - 근거가 부족하면 추측하지 않는다.

[회피 항목 판단 기준]
- presentation_repeated: category=participation, 발표가 많거나 반복적으로 진행된다는 근거가 있을 때 present로 추출한다. 단순히 발표가 있다는 내용은 제외한다.
- team_project, group_assignment: 실제 팀 프로젝트 또는 조별 과제가 명시된 경우만 추출한다. 단순 그룹 활동과 개인 실습은 제외한다.
- assignment_regular: category=difficulty, 매주 또는 정기적으로 과제를 제출하는 경우 present로 추출한다.
- exam_heavy: category=assessment, 시험 횟수, 비중 또는 부담이 높다고 명시된 경우 present로 추출한다. 단순히 시험이 어렵다는 내용은 제외한다.
- attendance_strict: category=class_method, 출석 체크가 엄격하거나 지각·결석 관리가 까다로운 경우 present로 추출한다.
- 신규 회피 특성은 value와 count를 null, frequency를 unknown으로 처리한다.
- 해당 조건에 부합하지 않는다는 명확한 근거가 있을 때만 absent로 추출한다.
- 판단 근거가 부족하거나 언급되지 않은 경우 추출하지 않는다.
- 동일 리뷰에서 동일 특성이 반복되어도 한 번만 추출한다.
[복수 특성 추출 및 판단 보완]
- 하나의 문장이 여러 특성의 근거가 되면 해당 특성을 모두 각각 추출한다.
- assessment_style을 추출하더라도 실제 시험, 발표, 팀 프로젝트, 과제 등의 개별 특성을 생략하지 않는다.
- 시험의 성적 반영 비중이 높거나 시험 중심 평가라고 명시되면 assessment_style의 exam을 추출한다.
- 시험 비중이나 시험 횟수가 명시되면 exam present도 별도로 추출한다.
- 시험 횟수나 난이도만으로 평가 중심성을 판단하지 않는다.
- 발표가 없거나 한 번만 진행된다고 명시되면 presentation_repeated absent를 추출한다.
- 발표의 반복 빈도가 명확하면 presentation과 presentation_repeated를 모두 추출한다.
- 매주 또는 정기적으로 개인 과제나 조별 과제를 진행하면 assignment_regular present를 추출한다.
- 팀 프로젝트 결과물과 발표가 평가에 사용되면 assessment_style과 함께 team_project 및 presentation을 각각 추출한다.
- 질문에 친절하게 답변한다는 표현만으로 question_response의 active를 판단하지 않는다. 친절도와 응답의 적극성 및 충분성을 구분한다.
- 활동의 존재 자체가 불확실한 추측이나 기억에 의존하는 경우 해당 활동을 추출하지 않는다.
- 활동의 존재는 확실하지만 빈도만 불확실하면 frequency=unknown으로 처리한다.
- 과제와 시험으로 인한 전체 학습 부담만으로 exam_heavy를 추출하지 않는다.
- 시험형 평가와 과제형 평가의 성적 반영 비중이 비슷하다고 명시되면 assessment_style mixed를 반드시 추출한다.
- 평가 방식이 여러 가지라는 사실만으로 mixed를 추출하지 않는다.

[부정 및 예외]
- '시험은 없다'는 exam의 absent로 처리한다.
- '중간고사는 없지만 기말고사는 있다'는 exam present로 처리한다.
- '발표가 없지는 않다'는 발표가 존재한다는 의미이므로 presentation present로 처리한다.
- '교수님에 대한 내용은 언급하지 않았다'는 교수자 특성을 추출하지 않는다.
- 조별 토론에서 토론 유형을 추측하지 않는다.
- 조별 과제의 value에 group을 넣지 않는다.
- 빈도 표현이 모호하면 unknown으로 둔다.
- 모든 결과는 원문 evidence로 뒷받침되어야 한다.
"""

def normalize_results(result, correction_logs):
    """확정된 분류 규칙만 보정하고 모든 변경 사항을 로그로 남긴다."""
    normalized = json.loads(json.dumps(result, ensure_ascii=False))

    for review in normalized["results"]:
        review_id = review["review_id"]
        for index, feature in enumerate(review["features"], start=1):
            name = feature["feature"]
            prefix = f"{review_id} / feature {index} ({name})"

            # feature에 따라 category를 결정적으로 보정
            expected_category = FEATURE_CATEGORY.get(name)
            if expected_category and feature["category"] != expected_category:
                correction_logs.append(
                    f"{prefix}: category {feature['category']} -> {expected_category}"
                )
                feature["category"] = expected_category

            if name in {"presentation_repeated", "assignment_regular", "exam_heavy", "attendance_strict"}:
                for field, expected in {"frequency": "unknown", "count": None, "value": None}.items():
                    if feature[field] != expected:
                        correction_logs.append(
                            f"{prefix}: {field} {feature[field]} -> {expected}"
                        )
                        feature[field] = expected

            # absent는 값·횟수·빈도를 가질 수 없음
            if feature["status"] == "absent":
                if feature["frequency"] != "unknown":
                    correction_logs.append(
                        f"{prefix}: absent frequency {feature['frequency']} -> unknown"
                    )
                    feature["frequency"] = "unknown"
                if feature["value"] is not None:
                    correction_logs.append(
                        f"{prefix}: absent value {feature['value']} -> null"
                    )
                    feature["value"] = None
                if feature["count"] is not None:
                    correction_logs.append(
                        f"{prefix}: absent count {feature['count']} -> null"
                    )
                    feature["count"] = None
                continue

            # 질문 응답의 적극성이 원문에 명시된 경우에만 세부 value를 보정
            # '적극적으로 답변'은 active를 뒷받침하는 명시적 근거로 취급한다.
            if (
                name == "question_response"
                and feature["value"] == "provided"
                and "적극적으로 답변" in feature["evidence"]
            ):
                correction_logs.append(
                    f"{prefix}: evidence에 '적극적으로 답변'이 있어 value provided -> active"
                )
                feature["value"] = "active"

            # group_activity는 조별 활동이라는 원문 근거가 있으면 activity로 보정
            if (
                name == "group_activity"
                and feature["value"] == "group"
                and "조별" in feature["evidence"]
            ):
                correction_logs.append(
                    f"{prefix}: 조별 활동 근거로 value group -> activity"
                )
                feature["value"] = "activity"

            # 개인 과제의 유형이 구체적으로 명시되지 않으면 other로 보정
            if (
                name == "individual_assignment"
                and feature["value"] == "individual"
                and "개인 과제" in feature["evidence"]
            ):
                correction_logs.append(
                    f"{prefix}: 일반 개인 과제 근거로 value individual -> other"
                )
                feature["value"] = "other"

            # feature별 허용 value가 아닌 값은 근거 없는 세부 분류이므로 null 처리
            allowed_values = FEATURE_VALUES.get(name, [])
            if feature["value"] is not None and feature["value"] not in allowed_values:
                correction_logs.append(
                    f"{prefix}: 허용되지 않은 value {feature['value']} -> null"
                )
                feature["value"] = None

            # 모호한 빈도 표현은 unknown으로 보정
            evidence = feature["evidence"]
            vague_frequency_terms = ["가끔", "종종", "자주 하지는", "자주 하지"]
            if any(term in evidence for term in vague_frequency_terms):
                if feature["frequency"] != "unknown":
                    correction_logs.append(
                        f"{prefix}: 모호한 빈도 {feature['frequency']} -> unknown"
                    )
                    feature["frequency"] = "unknown"

            # 원문에 발표 수행 형태가 직접 명시된 경우에만 value 보정
            if name == "presentation" and feature["value"] is None:
                if "개인 발표" in evidence:
                    correction_logs.append(
                        f"{prefix}: evidence에 '개인 발표'가 있어 value null -> individual"
                    )
                    feature["value"] = "individual"
                elif "조별 발표" in evidence or "팀 발표" in evidence:
                    correction_logs.append(
                        f"{prefix}: evidence에 조별/팀 발표가 있어 value null -> group"
                    )
                    feature["value"] = "group"

    # 시험 난이도는 시험의 존재를 전제로 하므로 exam present를 함께 보존한다.
    # 원문 evidence는 exam_difficulty의 evidence를 그대로 사용한다.
    for review in normalized["results"]:
        existing_names = {item["feature"] for item in review["features"]}
        exam_difficulty = next(
            (item for item in review["features"]
             if item["feature"] == "exam_difficulty"
             and item["status"] == "present"),
            None
        )
        if exam_difficulty and "exam" not in existing_names:
            review["features"].append({
                "category": FEATURE_CATEGORY["exam"],
                "feature": "exam",
                "status": "present",
                "frequency": "unknown",
                "value": None,
                "count": None,
                "evidence": exam_difficulty["evidence"]
            })
            correction_logs.append(
                f"{review['review_id']} / exam: exam_difficulty가 명시되어 exam present를 보완 추출"
            )

    return normalized

def validate_results(result, input_reviews):
    errors = []
    input_texts = {item["review_id"]: item["review_text"] for item in input_reviews}
    result_ids = [item["review_id"] for item in result["results"]]

    if len(result_ids) != len(set(result_ids)):
        errors.append("중복 review_id가 있습니다.")
    if set(result_ids) != set(input_texts):
        errors.append("입력 리뷰와 결과 리뷰 ID가 일치하지 않습니다.")

    for review in result["results"]:
        review_id = review["review_id"]
        original_text = input_texts.get(review_id, "")
        seen = set()

        for index, feature in enumerate(review["features"], start=1):
            prefix = f"{review_id} / feature {index}"
            name = feature["feature"]

            if name in seen:
                errors.append(f"{prefix}: 동일 feature 중복")
            seen.add(name)

            if name not in FEATURE_CATEGORY:
                errors.append(f"{prefix}: 허용되지 않은 feature")
                continue

            if feature["category"] != FEATURE_CATEGORY[name]:
                errors.append(f"{prefix}: category 오류")

            if feature["status"] not in ["present", "absent"]:
                errors.append(f"{prefix}: status 오류")

            if feature["frequency"] not in ["high", "medium", "low", "unknown"]:
                errors.append(f"{prefix}: frequency 오류")

            value = feature["value"]
            if value is not None and value not in FEATURE_VALUES[name]:
                errors.append(f"{prefix}: feature에 허용되지 않는 value")

            if feature["status"] == "absent":
                if feature["frequency"] != "unknown":
                    errors.append(f"{prefix}: absent frequency 오류")
                if value is not None or feature["count"] is not None:
                    errors.append(f"{prefix}: absent value/count 오류")

            if name == "assessment_style":
                if feature["status"] != "present":
                    errors.append(f"{prefix}: invalid assessment_style status")
                if value not in FEATURE_VALUES[name]:
                    errors.append(f"{prefix}: invalid assessment_style value")
                if feature["frequency"] != "unknown":
                    errors.append(f"{prefix}: invalid assessment_style frequency")
                if feature["count"] is not None:
                    errors.append(f"{prefix}: invalid assessment_style count")

            count = feature["count"]
            if count is not None and (type(count) is not int or count < 0):
                errors.append(f"{prefix}: count 오류")

            evidence = feature["evidence"]
            if not evidence or evidence not in original_text:
                errors.append(f"{prefix}: evidence가 원문에 없습니다.")

    return errors


def complete_explicit_features(result, input_reviews, correction_logs):
    import re

    sources = {
        r["review_id"]: r["content"]
        for r in input_reviews
    }

    for review in result["results"]:
        rid = review["review_id"]
        source = sources[rid]
        features = review["features"]

        for feature in features:
            evidence = feature.get("evidence")

            if not isinstance(evidence, str):
                continue

            if evidence in source:
                continue

            parts = [
                p.strip()
                for p in re.split(r"(?:\.{3,}|…+)", evidence)
                if p.strip()
            ]

            if len(parts) < 2:
                continue

            if not all(source.count(p) == 1 for p in parts):
                continue

            positions = [source.index(p) for p in parts]

            if not all(
                a + len(p) <= b
                for a, p, b in zip(
                    positions, parts, positions[1:]
                )
            ):
                continue

            restored = source[
                positions[0]:positions[-1] + len(parts[-1])
            ]

            feature["evidence"] = restored
            correction_logs.append(
                f"{rid} / {feature['feature']}: evidence restored"
            )


        for feature in features:
            evidence = feature.get("evidence", "")

            if (
                feature["feature"] == "quiz"
                and feature["status"] == "present"
                and feature.get("value") is None
                and isinstance(evidence, str)
                and evidence in source
                and re.search(r"온라인\s*퀴즈", evidence)
                and not re.search(r"아니|않|없|대신", evidence)
            ):
                feature["value"] = "online"
                correction_logs.append(
                    f"{rid} / quiz: explicit online type completed"
                )

        existing = {f["feature"] for f in features}

        def add(name, status, evidence, value=None):
            if name in existing or not evidence or evidence not in source:
                return

            features.append({
                "category": FEATURE_CATEGORY[name],
                "feature": name,
                "status": status,
                "frequency": "unknown",
                "value": value,
                "count": None,
                "evidence": evidence
            })

            existing.add(name)
            correction_logs.append(
                f"{rid} / {name}: explicit feature completed"
            )

        # Complete only explicit, missing avoidance features from source sentences.
        # Existing model labels are not overwritten.
        uncertain_text = re.compile(
            r"기억|것\s*같|듯|아마|예정|으면|다면|라면|수도|좋겠|"
            r"줄\s*알|다고\s*(?:들|하더|했지만|생각)|라고\s*(?:들|하더|생각)|"
            r"할\s*수\s*있|낼\s*수\s*있"
        )
        negative_text = re.compile(r"않|아니|없|못|대신")
        regular_positive = re.compile(
            r"(?:감상문|과제|보고서|에세이)(?:은|는|을|를|이|가|도)?\s*"
            r"(?:격주(?:로)?|매주|정기적으로)\s*"
            r"(?:냈|냅니다|내야|제출했|제출합|제출해야|나옵|나왔|"
            r"있습니다|있었|있어요|작성했|작성합|작성해야)"
        )
        regular_negative = re.compile(
            r"과제(?:은|는|을|를|이|가|도)?\s*정기적으로\s*"
            r"(?:내지\s*않|나오지\s*않|제출하지\s*않)|"
            r"정기\s*과제(?:는|가|도|은)?\s*없(?:습니다|었|어요|다|고)"
        )
        heavy_explicit = re.compile(
            r"시험\s*비중(?:이|은|도)?\s*(?:매우\s*|상당히\s*|꽤\s*)?높|"
            r"시험\s*범위(?:가|는)?\s*넓(?:어서|어)\s*"
            r"(?:시험\s*)?부담(?:은|이)?\s*(?:큰|컸|큽|높)|"
            r"시험(?:으로|으론)\s*(?:대부분|거의\s*전부)\s*평가"
        )
        exam_weights = re.compile(
            r"중간(?:고사|시험)\s*(\d{1,3})\s*%\s*,\s*"
            r"기말(?:고사|시험)\s*(\d{1,3})\s*%\s*,\s*"
            r"출석\s*(\d{1,3})\s*%\s*(?:입니다|예요|이에요)?"
        )
        regular_candidates = {}
        heavy_candidates = []
        exam_conflict = any(
            f["feature"] in ("exam", "exam_heavy") and f["status"] == "absent"
            for f in features
        )
        for sentence in re.finditer(r"[^.!?。！？\n]+", source):
            context = sentence.group().strip()
            if not context or uncertain_text.search(context):
                continue
            if regular_negative.search(context) and not re.search(
                r"없지\s*않|않지\s*않|않는\s*것은\s*아니|지만", context
            ):
                regular_candidates.setdefault("absent", context)
            if negative_text.search(context):
                continue
            if regular_positive.search(context):
                regular_candidates.setdefault("present", context)

            weights = exam_weights.fullmatch(context)
            clearly_high_weight = False
            if weights:
                mid, final, attendance = map(int, weights.groups())
                # Conservative fallback only: explicit 90%+ exam share, total 100%.
                clearly_high_weight = (
                    mid + final + attendance == 100 and mid + final >= 90
                    and mid > 0 and final > 0
                )
            if heavy_explicit.search(context) or clearly_high_weight:
                heavy_candidates.append(context)

        if len(regular_candidates) == 1:
            regular_status, regular_evidence = next(iter(regular_candidates.items()))
            add("assignment_regular", regular_status, regular_evidence)

        if heavy_candidates and not exam_conflict and not re.search(
            r"시험\s*(?:비중|부담)(?:이|은|는)?\s*(?:낮|적|크지\s*않|높지\s*않)|"
            r"시험(?:은|이)?\s*없", source
        ):
            add("exam_heavy", "present", heavy_candidates[0])

        for feature in list(features):
            name = feature["feature"]
            status = feature["status"]
            evidence = feature["evidence"]

            if name == "presentation":
                if status == "absent":
                    add("presentation_repeated", "absent", evidence)
                elif status == "present":
                    if feature.get("count") == 1:
                        add("presentation_repeated", "absent", evidence)
                    elif feature["frequency"] in ("high", "medium"):
                        add("presentation_repeated", "present", evidence)
                    elif isinstance(evidence, str) and evidence and evidence in source:
                        context = evidence

                        if source.count(evidence) == 1:
                            start = source.index(evidence)
                            for sentence in re.finditer(r"[^.!?。！？\n]+", source):
                                if sentence.start() <= start and start + len(evidence) <= sentence.end():
                                    context = sentence.group().strip()
                                    break

                        repeated = re.search(
                            r"발표(?:가|를|도|는|은|만)?\s*"
                            r"(?:여러\s*(?:번|차례)|수\s*차례|두\s*(?:번|차례)|"
                            r"(?:[2-9]|[1-9]\d+)\s*(?:번|회|차례))\s*"
                            r"(?:있|했|하|진행)",
                            context
                        )

                        uncertain = re.search(
                            r"없|않|아니|못|기억|것\s*같|듯|아마|예정|했으면|있으면|"
                            r"(?:있을|할|진행할|했을)\s*줄|"
                            r"(?:있을|할|진행할)\s*수도|"
                            r"실제로\s*(?:딱\s*)?(?:한|1)\s*(?:번|회|차례)\s*만",
                            context
                        )

                        count = feature.get("count")

                        if not uncertain:
                            if repeated:
                                add("presentation_repeated", "present", context)
                            elif type(count) is int and count >= 2:
                                add("presentation_repeated", "present", evidence)

            if name in ("group_assignment", "individual_assignment"):
                if (
                    status == "present"
                    and isinstance(evidence, str)
                    and evidence
                    and evidence in source
                    and "absent" not in regular_candidates
                    and not uncertain_text.search(evidence)
                    and not re.search(
                        r"(?:매주|격주|정기적으로)\s*(?:(?:내지|나오지|제출하지)\s*않|안\s*내)"
                        r"|(?:매주|격주|정기적으로)\s*(?:과제|보고서|감상문)(?:가|는|은)?\s*없",
                        evidence
                    )
                    and re.search(r"매주|격주|정기적으로|매\s*수업", evidence)
                ):
                    add("assignment_regular", "present", evidence)

            if name == "exam_heavy" and status == "present":
                add("exam", "present", evidence)

                if re.search(
                    r"시험\s*비중이?\s*(?:매우\s*)?높",
                    evidence
                ) and not re.search(r"않|아니", evidence):
                    add("assessment_style", "present", evidence, "exam")

    return result


def _analyze_batch(input_reviews):
    """리뷰 목록을 AI로 분석하고 보정 및 검증한 결과를 반환한다."""

    if not input_reviews:
        raise ValueError("분석할 리뷰가 없습니다.")

    review_text = "\n".join(
        f"{item['review_id']}: {item['content']}"
        for item in input_reviews
    )

    response = call_api_with_retry(
        client,
        model=MODEL,
        instructions=instructions,
        input=review_text,
        text={
            "format": {
                "type": "json_schema",
                "name": "course_review_analysis",
                "strict": True,
                "schema": schema
            }
        }
    )

    raw_result = json.loads(response.output_text)

    correction_logs = []
    normalized_result = normalize_results(raw_result, correction_logs)
    normalized_result = complete_explicit_features(
        normalized_result, input_reviews, correction_logs
    )


    validation_reviews = [
        {
            "review_id": item["review_id"],
            "review_text": item["content"]
        }
        for item in input_reviews
    ]

    validation_errors = validate_results(
        normalized_result,
        validation_reviews
    )

    if validation_errors:
        raise ValueError({
            "message": "분석 결과 검증에 실패했습니다.",
            "errors": validation_errors
        })

    return {
        "results": normalized_result["results"],
        "correction_logs": correction_logs
    }



def analyze_reviews(input_reviews):
    if not input_reviews:
        raise ValueError("No reviews provided.")

    ids = [item["review_id"] for item in input_reviews]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate review IDs.")

    results = []
    correction_logs = []

    for i in range(0, len(input_reviews), 5):
        batch = _analyze_batch(input_reviews[i:i+5])
        results.extend(batch["results"])
        correction_logs.extend(batch["correction_logs"])

    return {
        "results": results,
        "correction_logs": correction_logs
    }
