
# ==========================================
# 강의 평가 자연어 분석 테스트 코드
# 1단계: Python 자체 테스트
# ==========================================


# 1. 허용할 분석 항목
ALLOWED_FEATURES = {
    "presentation",
    "discussion",
    "team_project",
    "group_assignment",
    "group_activity",
    "individual_assignment",
    "exam",
    "quiz",
    "professor_kindness",
    "student_care",
    "question_response",
    "feedback",
    "class_style",
    "difficulty",
    "workload",
    "pace",
}

# 2. 허용할 상태 분류
ALLOWED_STATUS = {
    "present",
    "absent",
    "unknown",
}

# 3. 허용할 빈도 분류
ALLOWED_FREQ = {
    "high",
    "medium",
    "low",
    "unknown",
}


# ==========================================
# 4. 분석 결과 검증 함수
# ==========================================

def validate_result(result, review_id):

    # 리뷰 ID 확인
    assert result["review_id"] == review_id

    # 문장 목록 확인
    assert isinstance(result["sentences"], list)

    for sentence in result["sentences"]:

        # 문장 내용 확인
        assert isinstance(sentence["sentence_text"], str)

        # 특성 목록 확인
        assert isinstance(sentence["features"], list)

        for feature in sentence["features"]:

            # 분석 항목이 허용된 값인지 확인
            assert feature["feature"] in ALLOWED_FEATURES

            # 상태가 허용된 값인지 확인
            assert feature["status"] in ALLOWED_STATUS

            # 빈도가 허용된 값인지 확인
            assert feature["frequency"] in ALLOWED_FREQ

            # 근거 문장이 실제 원문에 포함되어 있는지 확인
            assert feature["evidence"] in sentence["sentence_text"]

            # absent 또는 unknown이면 빈도는 unknown이어야 함
            if feature["status"] in {"absent", "unknown"}:
                assert feature["frequency"] == "unknown"

            # 횟수가 있다면 0 이상의 정수여야 함
            count = feature.get("count")

            if count is not None:
                assert isinstance(count, int)
                assert count >= 0

    return True


# ==========================================
# 5. 테스트 데이터
# ==========================================

fixtures = [

    # 테스트 1: 하나의 문장에서 여러 특성 추출
    {
        "review_id": "test_001",
        "sentences": [
            {
                "sentence_text": "교수님은 친절하고 매주 조별 발표를 합니다.",
                "features": [
                    {
                        "feature": "professor_kindness",
                        "status": "present",
                        "frequency": "unknown",
                        "evidence": "교수님은 친절하고",
                        "count": None
                    },
                    {
                        "feature": "presentation",
                        "status": "present",
                        "frequency": "high",
                        "evidence": "매주 조별 발표를 합니다.",
                        "count": None
                    }
                ]
            }
        ]
    },

    # 테스트 2: 언급하지 않은 특성은 추출하지 않음
    {
        "review_id": "test_002",
        "sentences": [
            {
                "sentence_text": "수업이 재미있습니다.",
                "features": []
            }
        ]
    },

    # 테스트 3: 빈도가 모호하면 unknown
    {
        "review_id": "test_003",
        "sentences": [
            {
                "sentence_text": "발표를 가끔 합니다.",
                "features": [
                    {
                        "feature": "presentation",
                        "status": "present",
                        "frequency": "unknown",
                        "evidence": "발표를 가끔 합니다.",
                        "count": None
                    }
                ]
            }
        ]
    },

    # 테스트 4: 원문에 없는 근거 문장은 거부
    {
        "review_id": "test_004",
        "sentences": [
            {
                "sentence_text": "교수님은 친절합니다.",
                "features": [
                    {
                        "feature": "professor_kindness",
                        "status": "present",
                        "frequency": "unknown",
                        "evidence": "교수님은 불친절합니다.",
                        "count": None
                    }
                ]
            }
        ]
    },

    # 테스트 5: absent인데 frequency가 high이면 거부
    {
        "review_id": "test_005",
        "sentences": [
            {
                "sentence_text": "발표는 없습니다.",
                "features": [
                    {
                        "feature": "presentation",
                        "status": "absent",
                        "frequency": "high",
                        "evidence": "발표는 없습니다.",
                        "count": None
                    }
                ]
            }
        ]
    }
]


# ==========================================
# 6. 테스트 실행 함수
# ==========================================

def run_self_tests():

    passed = 0
    failed = 0

    for fixture in fixtures:

        review_id = fixture["review_id"]

        try:
            validate_result(fixture, review_id)

            # 4번과 5번은 오류가 발생해야 정상
            if review_id in {"test_004", "test_005"}:
                print(f"[FAIL] {review_id}: 오류를 발견하지 못했습니다.")
                failed += 1

            else:
                print(f"[PASS] {review_id}")
                passed += 1

        except (AssertionError, KeyError, TypeError) as error:

            # 4번과 5번은 검증 실패가 정상
            if review_id in {"test_004", "test_005"}:
                print(f"[PASS] {review_id}: 잘못된 결과를 거부했습니다.")
                passed += 1

            else:
                print(f"[FAIL] {review_id}: {error}")
                failed += 1

    print("\n========== 테스트 결과 ==========")
    print(f"통과: {passed}/5")
    print(f"실패: {failed}/5")

    if failed == 0:
        print("모든 테스트가 통과했습니다.")
    else:
        print("실패한 테스트를 확인해야 합니다.")


# ==========================================
# 7. 프로그램 실행
# ==========================================

if __name__ == "__main__":
    run_self_tests()
