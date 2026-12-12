# AI
강의평 분석 및 개인 맞춤형 교양 추천 알고리즘 개발

## 추천 프로토타입 실행

```powershell
python -m recommendation.sample_data
python -m unittest discover -s tests -v
```

`recommend(student, weights, courses)`는 학생의 7개 성향 점수(0~100)와 강의 특성을 비교합니다.
`weights`를 생략하거나 `None`을 전달하면 모든 항목에 가중치 1을 적용합니다.
일부 가중치만 지정하면 생략된 항목은 1이며, 0은 해당 항목을 비교에서 제외합니다.
음수 가중치와 모든 가중치가 0인 입력은 `ValueError`로 처리합니다.

강의 입력은 `course_id`, `course_name`, `professor_name`, `features`를 포함합니다.
`features`에는 성향 변수별로 `{"status": "present", "frequency": "low"}` 같은 값을 넣습니다.
누락되거나 확인되지 않은 특성은 계산에서 제외합니다. `data_coverage`는 0~1 비율입니다.
실제 리뷰 분석 JSON을 연동할 때는 강의별 특성을 집계한 뒤
`convert_course_features`가 받는 형식으로 변환하면 됩니다.

## FastAPI 실행

Python 3.12 환경에서 프로젝트 루트 기준으로 실행합니다.

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
$env:RECOMMENDATION_TOP_N = "5"
$env:RECOMMENDATION_NLP_JSON_PATH = "data/samples/nlp_response.json"
python -m uvicorn recommendation.api:app --host 127.0.0.1 --port 8000
```

샘플 경로 설정은 로컬 개발용입니다. 운영에서는 실제 NLP 집계 JSON 파일 경로를 지정하거나 Spring Boot 요청에 집계 데이터를 포함합니다.

NLP 분석 서버는 `OPENAI_API_KEY`를 환경이나 `.env`에 설정한 뒤 `python -m uvicorn review_analysis.api:app --host 127.0.0.1 --port 8001`로 실행합니다. 분석기 자체 검증은 `python -m review_analysis.course_review_analyzer`로 실행하며 OpenAI 호출 없이 분석 결과의 형식을 검사합니다.

| 경로 | 용도 |
| --- | --- |
| [GET /health](http://127.0.0.1:8000/health) | 프로세스 응답 확인. `{"status":"ok"}` 반환 |
| [GET /docs](http://127.0.0.1:8000/docs) | Swagger UI |
| [GET /openapi.json](http://127.0.0.1:8000/openapi.json) | Spring Boot 연동용 OpenAPI 스키마 |
| POST /api/v1/recommend | 교양 강의·분반 추천 |

## Spring Boot 연동 명세

`POST /api/v1/recommend`에 `Content-Type: application/json`으로 요청합니다.

| 필드 | 타입 | 검증 및 의미 |
| --- | --- | --- |
| `user_id` | 정수 | 필수. 추천 점수 계산에는 사용하지 않습니다. |
| `answers` | 객체 배열 | `question_id` 1~28을 한 번씩 포함합니다. `answer`는 1~5 정수입니다. |
| `importance_weights` | 객체 배열 | `question_id` 1~7을 한 번씩 포함합니다. `weight`는 1~5 정수입니다. |
| `avoidances` | 문자열 배열 | 선택. `PRESENTATION`, `TEAM_PROJECT`, `WEEKLY_ASSIGNMENT`, `EXAM_HEAVY`, `STRICT_ATTENDANCE`만 허용하며 각 코드는 한 번만 포함할 수 있습니다. |
| `nlp_response` | 객체 또는 `null` | 선택. NLP 응답 JSON 전체를 중첩 객체로 전달합니다. 생략하거나 `null`이면 설정된 공급자를 사용합니다. |

배열의 순서는 자유입니다. 문자열, 불리언, 소수 표현은 정수 필드에서 거부됩니다.

`avoidances`를 생략하거나 빈 배열을 보내면 기존 추천 결과를 반환합니다. 중복, 미지원 코드, `null` 또는 배열이 아닌 값은 HTTP 422를 반환합니다.

### 회피 항목 감점

기존 A~G 가중 적합도를 계산한 뒤, 선택한 회피 항목의 NLP 관련 후기 수를 기준으로 아래 감점을 적용합니다.

| 관련 후기 수 | 항목별 감점 |
| --- | ---: |
| 0건, `null`, 누락 | 0점 |
| 1~4건 | 7.5점 |
| 5건 이상 | 15점 |

항목별 감점을 합산해 최대 30점을 빼고 최종 점수의 하한을 0점으로 적용한 뒤 순위를 정합니다. 감점만으로 후보를 제외하지 않습니다. `cautions`에는 관련 후기 수와 항목별 감점을 한국어로 표시합니다. 합계가 30점을 넘으면 상한 안내를 추가하고 해당 항목을 모두 표시합니다.

임시 매핑은 설문 1~4번을 A1~A4, 5~8번을 B1~B4, 같은 방식으로 25~28번을 G1~G4에 연결합니다.
중요도 1~7번은 W-A~W-G에 연결합니다. 최종 설문 문항표와 대조 후 두 매핑 상수를 확정해야 합니다.
Spring Boot는 역문항도 원래 응답값으로 전송합니다. 기존 `score_preferences`가 역채점합니다.

### 전체 요청 예시

파일 공급을 사용하는 요청 예시입니다. 요청마다 NLP 데이터를 보낼 경우 아래 객체에 `nlp_response`를 추가합니다.

```json
{
  "user_id": 1,
  "answers": [
    {"question_id": 1, "answer": 4}, {"question_id": 2, "answer": 4},
    {"question_id": 3, "answer": 4}, {"question_id": 4, "answer": 2},
    {"question_id": 5, "answer": 4}, {"question_id": 6, "answer": 4},
    {"question_id": 7, "answer": 4}, {"question_id": 8, "answer": 2},
    {"question_id": 9, "answer": 4}, {"question_id": 10, "answer": 4},
    {"question_id": 11, "answer": 4}, {"question_id": 12, "answer": 2},
    {"question_id": 13, "answer": 4}, {"question_id": 14, "answer": 4},
    {"question_id": 15, "answer": 4}, {"question_id": 16, "answer": 2},
    {"question_id": 17, "answer": 4}, {"question_id": 18, "answer": 4},
    {"question_id": 19, "answer": 4}, {"question_id": 20, "answer": 2},
    {"question_id": 21, "answer": 4}, {"question_id": 22, "answer": 4},
    {"question_id": 23, "answer": 4}, {"question_id": 24, "answer": 2},
    {"question_id": 25, "answer": 4}, {"question_id": 26, "answer": 4},
    {"question_id": 27, "answer": 4}, {"question_id": 28, "answer": 2}
  ],
  "importance_weights": [
    {"question_id": 1, "weight": 5}, {"question_id": 2, "weight": 3},
    {"question_id": 3, "weight": 3}, {"question_id": 4, "weight": 3},
    {"question_id": 5, "weight": 3}, {"question_id": 6, "weight": 3},
    {"question_id": 7, "weight": 3}
  ],
  "avoidances": ["PRESENTATION", "TEAM_PROJECT"]
}
```

### HTTP 200 응답 예시

위 요청으로 [감점 테스트 fixture](tests/fixtures/nlp_response_avoidance_boundaries.json)를 조회한 예시입니다. 1분반은 발표 후기 1건과 팀 프로젝트 후기 4건으로 75점에서 60점이 되어 2순위로 내려갑니다.

```json
{
  "recommendations": [
    {
      "course_id": 1209,
      "section_id": 2,
      "professor_id": 15,
      "rank": 1,
      "match_score": 62.5,
      "reason": "",
      "cautions": []
    },
    {
      "course_id": 1209,
      "section_id": 1,
      "professor_id": 15,
      "rank": 2,
      "match_score": 60.0,
      "reason": "",
      "cautions": [
        "발표 회피 항목: 관련 후기 1건 (항목별 감점 7.5점).",
        "팀 프로젝트 회피 항목: 관련 후기 4건 (항목별 감점 7.5점)."
      ]
    }
  ]
}
```

- `course_id`는 정수입니다. `section_id`는 분반 추천에서 정수, 과목 단위 추천에서 `null`입니다. `professor_id`는 항상 응답에 포함되며, NLP에서 받은 정수 ID 또는 미식별을 뜻하는 `null`입니다.
- `rank`는 1부터 시작합니다. `match_score`는 회피 감점을 반영한 0~100 점수입니다.
- `reason`은 기존 추천 이유를 공백으로 합친 문자열입니다. 이유가 없으면 빈 문자열입니다. `cautions`는 성향 차이와 회피 감점 이유를 담는 문자열 배열입니다.
- `RECOMMENDATION_TOP_N`은 양의 정수이며 기본값은 5입니다. 순위를 산출한 후보가 적으면 그 수만큼 반환합니다.
- 과목·교수자 조합별로 정상 분반을 우선합니다. `insufficient_data: true` 분반은 후보에서 제외하고, 같은 과목·교수자의 과목 집계가 충분하며 점수화할 특성이 있으면 과목 후보를 한 번 추가합니다. 정상 분반과 부족 분반이 함께 있으면 정상 분반과 과목 후보가 함께 순위에 오를 수 있습니다. `insufficient_data: false`인 분반에 점수화할 특성이 없는 경우에는 과목 후보 추가 조건이 발생하지 않습니다. 추천 가능한 후보가 없으면 `200 {"recommendations":[]}`을 반환합니다.
- 필수 입력 누락, 설문 ID 중복, 범위 오류, 잘못된 요청 집계는 HTTP 422와 `detail` 오류 배열로 반환합니다. 파일 공급 경로 미설정, 읽기 실패, 잘못된 파일 집계는 HTTP 503과 `{"detail":"..."}`을 반환합니다.

### NLP 데이터 공급

요청에 `nlp_response` 객체가 있으면 해당 요청에서만 사용합니다. 유효한 빈 집계는 빈 추천 배열을 반환하며, 잘못된 집계는 파일 공급으로 넘어가지 않고 HTTP 422를 반환합니다. 필드가 없거나 `null`이면 `get_nlp_provider`를 통해 `RECOMMENDATION_NLP_JSON_PATH`에 지정된 파일을 요청마다 읽습니다. 운영 기본 데이터 파일은 없습니다.

기존 [NLP 응답 샘플](data/samples/nlp_response.json)과 후기 23건을 담은 [NLP 응답 샘플](data/samples/nlp_response_1209.json)은 `analysis_results`와 `aggregated_results` 배열을 담은 객체입니다. 그대로 중첩해 보낼 수 있습니다. `review_id`는 문자열이고, `course_id`는 정수입니다. NLP는 과목 집계를 `(course_id, professor_id)`, 분반 집계를 `(course_id, section_id, professor_id)`로 구분합니다. `section_id`는 과목 집계에서 `null`, 분반 집계에서 정수입니다. `professor_id`가 `null`이거나 생략된 레거시 집계는 해당 과목의 동일한 미식별 그룹에 속하며, 명시된 교수자 ID와 별도로 처리합니다. 운영용 식별자 매핑은 실제 MySQL 데이터와 대조해야 합니다.

최신 샘플의 `aggregated_results[*].avoidance_counts`에는 회피 코드를 키로, 해당 과목 또는 분반의 고유 관련 후기 수를 값으로 담습니다. 값은 음이 아닌 정수 또는 `null`입니다. `0`은 관련 없음이 명시된 경우, `null`은 근거가 불명확하거나 없는 경우입니다. 이전 응답처럼 객체가 없거나 일부 키가 누락되어도 사용할 수 있습니다. 추천은 NLP가 집계한 수를 사용하며 분반에 근거가 없을 때 다른 분반이나 과목 집계에서 가져오지 않습니다.

두 공급 방식 모두 `convert_nlp_response`와 `recommend_ag`를 사용합니다. D는 `class_style`, G는 `class_structure`의 값 분포를 사용합니다.

#### A·B 성향 점수 (기획 확인 전 제안 기준)

| 성향 | NLP category | `features`의 키 |
| --- | --- | --- |
| A (발표·토론) | `participation` | `presentation`, `discussion` |
| B (팀플·협업) | `collaboration` | `team_project`, `group_assignment`, `group_activity` |

각 특성의 `frequency_distribution`에서 `low`는 2점, `medium`은 3점, `high`는 5점입니다. 각 빈도의 후기 수를 가중치로 사용해 `(2×low + 3×medium + 5×high) / (low + medium + high)`를 계산합니다. 예를 들어 `medium`과 `high`가 각각 1건이면 4점입니다. 같은 후기의 동일 특성 중복은 NLP 집계에서 제거합니다. 서로 다른 특성에는 같은 후기가 포함될 수 있어, 특성별 평균 중 가장 높은 점수를 성향 점수로 사용합니다.

알려진 빈도가 없을 때는 관련 특성이 모두 집계에 있고, 각 특성의 언급이 하나 이상이며 모두 명시적 부재(`absent_count == mention_count`, `present_count == 0`)인 경우에만 1점입니다. 미언급, 판단 불가, 존재는 확인됐으나 빈도가 `unknown`인 경우는 점수 근거에서 제외합니다. 점수 근거가 없고 전체 부재 조건도 충족하지 못하면 `null`입니다.

A·B 점수는 설문 선호도와 비교하는 데 사용합니다. 회피 감점은 별도로 `avoidance_counts`를 사용해 적합도 계산 후 적용합니다. 예를 들어 발표 성향은 발표·토론의 빈도를 사용하고, 발표 회피 감점은 `avoidance_counts.PRESENTATION`을 사용합니다.

#### C 성향 점수

C는 평가 방식의 중심성을 나타냅니다. NLP의 `assessment` 카테고리에서 `features.assessment_style.value_distribution`을 읽어 `exam`은 1점, `mixed`는 3점, `assignment`는 5점으로 계산합니다. 각 값의 후기 수를 가중치로 사용합니다. 예를 들어 `exam` 2건과 `assignment` 3건이면 `(1×2 + 5×3) / 5 = 3.4`점입니다.

미추출 값과 `unknown`은 가중 평균에서 제외합니다. 인정되는 값의 후기 수가 0이거나 해당 집계의 `insufficient_data`가 `true`이면 C 점수는 `null`이며 적합도 계산에서 제외됩니다. `EXAM_HEAVY` 회피 감점은 `avoidance_counts.EXAM_HEAVY`를 기준으로 적합도 계산 후 별도로 적용합니다.

### E 교수자 소통과 F 학습 부담

| 성향 | category.feature | 1점 | 3점 | 5점 |
|---|---|---|---|---|
| E | `instructor.question_response` | insufficient | mixed | active |
| E | `instructor.feedback` | not_provided | mixed | provided |
| F | `difficulty.difficulty` | easy | medium, mixed | hard |
| F | `assessment.exam_difficulty` | easy | medium | hard |
| F | `difficulty.workload` | low | medium | high |
| F | `difficulty.pace` | slow | medium | fast |

원본 NLP 점수가 `null`이어도 각 성향에 속한 특성의 `value_distribution`에서 **Σ(점수 × 관측 건수) / Σ관측 건수**를 계산합니다.
한 후기에서 여러 특성이 추출되면 그 후기가 여러 번 반영될 수 있습니다. 예를 들어 난이도 easy 2건과 학습량 high 1건이면 F는 (1×2 + 5×1) / 3 ≈ 2.33점입니다.

표에 없는 값과 `unknown`, category가 다른 특성은 분자와 분모에서 제외합니다. E에는 교수자 친절도와 학생 배려를 포함하지 않습니다.
유효한 관측이 없는 성향은 `null`로 두고 적합도 계산에서 제외합니다. `insufficient_data`가 `true`인 집계는 모든 성향을 `null`로 둡니다.

`data/samples/nlp_response_course101.json`은 백엔드에서 전달한 집계 전용 테스트 샘플입니다. 추천 API의 `nlp_response`는 `analysis_results`와 `aggregated_results`를 모두 요구합니다. 테스트에서는 후기별 분석을 추가로 만들어내지 않고 `analysis_results: []`를 붙인 요청으로 101번 1분반의 추천 및 회피 감점을 검증합니다.

### Spring Boot 호출 예시

아래 예시는 Spring `RestClient`와 Jackson을 사용합니다. `answers`와 `importanceWeights`는 위 계약을 따르는 배열이며, `latestNlpJson`은 Spring Boot가 확보한 집계 JSON 문자열입니다. 파일 공급을 사용할 때는 `nlp_response`를 생략합니다.

```java
ObjectNode request = objectMapper.createObjectNode();
request.put("user_id", userId);
request.set("answers", objectMapper.valueToTree(answers));
request.set("importance_weights", objectMapper.valueToTree(importanceWeights));
request.set("avoidances", objectMapper.valueToTree(java.util.List.of("PRESENTATION", "TEAM_PROJECT")));
request.set("nlp_response", objectMapper.readTree(latestNlpJson));

JsonNode result = RestClient.create(aiBaseUrl)
    .post()
    .uri("/api/v1/recommend")
    .contentType(MediaType.APPLICATION_JSON)
    .body(request)
    .retrieve()
    .body(JsonNode.class);
```

예진님과 `nlp_response` 필드명 및 채택 여부, 생략과 `null`일 때의 파일 공급, 두 배열을 포함한 운영 집계 스키마를 확정합니다. MySQL 강의 키와 NLP 과목·분반 식별자의 대응 및 변환 책임, 최종 설문·중요도 문항 ID도 확인합니다. Spring Boot의 `section_id: null`, 빈 추천 배열, 422 및 503 응답 처리도 함께 확인합니다.

## Render 배포 설정

Render에서 Python Web Service를 만들고 저장소 루트를 사용합니다.

| 항목 | 설정 |
| --- | --- |
| Runtime | Python 3. `.python-version`으로 3.12 계열 선택 |
| Build Command | `python -m pip install -r requirements.txt` |
| Start Command | `python -m uvicorn recommendation.api:app --host 0.0.0.0 --port $PORT` |
| Health Check Path | `/health` |

| 환경 변수 | 설정 |
| --- | --- |
| `PORT` | Render 제공 값을 사용합니다. |
| `RECOMMENDATION_TOP_N` | 선택. 양의 정수이며 기본값은 `5`입니다. |
| `RECOMMENDATION_NLP_JSON_PATH` | 파일 공급을 사용하는 경우 필요합니다. Render에서 읽을 수 있는 운영 JSON 경로를 지정합니다. 예를 들어 Secret File이 `nlp_response.json`이면 `/etc/secrets/nlp_response.json`입니다. |

`/health`는 프로세스 응답을 확인합니다. 요청에 NLP 객체가 없고 파일 경로도 설정되지 않은 경우 추천 API는 `503 {"detail":"Course data source is not configured"}`를 반환합니다. 가상환경, `.env`, 인증 파일과 운영 집계 파일은 Git 외부에서 관리합니다.

[Render FastAPI 배포](https://render.com/docs/deploy-fastapi) · [Python 버전](https://render.com/docs/python-version) · [환경 변수와 Secret Files](https://render.com/docs/configure-environment-variables)
