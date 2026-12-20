# 🎓 GDGoC Toy Project | AI

> **강의평 분석과 학습 성향 기반 개인 맞춤형 교양 과목 추천 서비스**

학생의 학습 성향과 실제 강의 운영 특성을 비교하여 나에게 맞는 교양 과목을 추천합니다.

강의평에서 발표, 팀 프로젝트, 과제, 시험, 교수자 소통 등의 특성을 추출하고, 설문 결과와 비교하여 **추천 점수, 추천 이유, 주의사항**을 제공합니다.

[🌐 서비스 바로가기](https://fe-nine-rust.vercel.app/) | [📖 AI API Docs](https://gdgoc-recommendation-api.onrender.com/docs)

---

## 🛠 Tech Stack

| Category | Technology |
| --- | --- |
| Language | Python 3.12 |
| NLP | OpenAI API |
| Recommendation | Rule-based Scoring, Weighted Similarity |
| API Server | FastAPI, Pydantic, Uvicorn |
| Deployment | Render |
| Collaboration | Git, GitHub |

---

## 🔄 AI Pipeline

```text
강의평 데이터
      ↓
[NLP Analysis]
강의 운영 특성 추출 및 집계
      ↓
과목·분반·교수별 강의 프로필 생성
      ↓
[Recommendation]
학습 성향 설문 점수화 (A~G)
      ↓
사용자 성향과 강의 특성 비교
      ↓
가중 적합도 계산 + 회피 항목 감점
      ↓
추천 순위 · 추천 이유 · 주의사항 생성
      ↓
FastAPI → Spring Boot → Frontend
```

---

## 👩‍💻 Roles & Responsibilities

| 담당 | 역할 | 주요 구현 내용 |
| --- | --- | --- |
| 남정현 | NLP Analysis | 강의평 분석, 수업 특성 추출, 후기 근거 및 회피 항목 집계 |
| 배재경 | Recommendation | 설문 점수화, 개인 맞춤형 추천 알고리즘, 추천 이유·주의사항 생성, FastAPI 연동 |
| 공통 | AI Integration | NLP–추천 시스템 연동, 데이터 구조 설계 및 통합 테스트 |

---

## ✨ Key Features

### 01. NLP 기반 강의평 분석

**담당: 남정현**

자연어 강의평을 분석하여 추천에 필요한 수업 운영 특성을 추출합니다.

- **수업 특성 추출:** 발표·토론, 팀 프로젝트, 과제, 시험, 교수자 소통, 학습 부담 등
- **특성 구조화:** 활동 존재 여부(`present` / `absent` / `unknown`), 빈도, 후기 근거 기록
- **강의별 데이터 집계:** 과목·분반·교수 단위 분석 결과 통합
- **회피 항목 분석:** 정기 과제, 시험 부담 등 관련 후기 탐지 및 집계
- **오탐 방지:** 부정 표현과 불확실한 표현을 구분하여 분석 정확도 개선

분석 결과는 `analysis_results`, `aggregated_results`, `features`, `avoidance_counts` 등의 구조화된 데이터로 추천 알고리즘에 전달됩니다.

### 02. 학습 성향 기반 개인 맞춤형 추천

**담당: 배재경**

사용자의 설문 응답과 NLP 기반 강의 특성을 비교하여 추천 점수를 계산합니다.

#### 학습 성향 점수화

28개 설문 문항을 7가지 성향으로 점수화하고, 사용자별 중요도 가중치를 적용합니다.

| Dimension | 학습 성향 |
| --- | --- |
| A | 발표·토론 |
| B | 협업 방식 |
| C | 평가 방식 |
| D | 이론·실습 방식 |
| E | 교수자 소통 |
| F | 학습 부담 |
| G | 수업 운영 방식 |

#### 추천 점수 및 순위 계산

- NLP 분석 결과를 A~G 강의 성향 점수로 변환
- 사용자 성향과 강의 특성 간 차원별 적합도 계산
- 중요도 가중치를 적용하여 최종 추천 점수 산출
- 분석 근거가 부족한 차원은 계산에서 제외
- 과목·분반·교수별 추천 후보 구분 및 중복 추천 방지
- 상위 5개 맞춤형 강의 추천

**차원별 적합도 계산**

`100 - 25 × |학생 성향 점수 - 강의 성향 점수|`

#### 회피 항목 반영

사용자가 피하고 싶은 수업 요소를 선택하면, 관련 강의평 근거에 따라 추천 점수를 조정합니다.

- 발표 (`PRESENTATION`)
- 팀 프로젝트 (`TEAM_PROJECT`)
- 정기 과제 (`WEEKLY_ASSIGNMENT`)
- 시험 부담 (`EXAM_HEAVY`)
- 엄격한 출석 (`STRICT_ATTENDANCE`)

관련 후기 수에 따라 항목별 7.5점 또는 15점을 감점하며, 누적 감점은 최대 30점으로 제한합니다.

#### 추천 이유 및 주의사항 생성

단순한 추천 순위뿐 아니라 **추천 결과에 대한 설명**을 제공합니다.

- **추천 이유 (`reason`):** 사용자와 강의의 성향이 잘 맞는 항목을 자연어로 설명
- **주의사항 (`cautions`):** 성향 차이가 큰 항목 또는 선택한 회피 조건과 관련된 후기 근거 안내
- **개인화 설명:** 같은 강의라도 사용자 성향에 따라 서로 다른 추천 이유와 주의사항 생성

주의사항이 없으면 빈 배열을 반환하여 프론트엔드에서 해당 영역을 숨깁니다.

---

## 📁 Project Structure

```text
AI/
├── review_analysis/       # NLP 강의평 분석
│   ├── api.py
│   └── review_analysis_service.py
├── recommendation/        # 개인 맞춤형 추천
│   ├── api.py
│   ├── ag_recommender.py
│   ├── survey_scoring.py
│   └── course_features.py
├── data/samples/          # 테스트용 샘플 데이터
├── tests/                 # 단위 및 통합 테스트
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### 1. Install

Python 3.12 환경에서 실행합니다.

```bash
python -m pip install -r requirements.txt
```

### 2. Run NLP Server

`OPENAI_API_KEY` 환경 변수를 설정한 후 실행합니다.

```bash
python -m uvicorn review_analysis.api:app --host 127.0.0.1 --port 8001
```

### 3. Run Recommendation Server

로컬 개발용 샘플 데이터를 사용하는 예시입니다.

```powershell
$env:RECOMMENDATION_NLP_JSON_PATH = "data/samples/nlp_response.json"
python -m uvicorn recommendation.api:app --host 127.0.0.1 --port 8000
```

### 4. Run Tests

```bash
python -m unittest discover -s tests -v
```

---

## 🔗 API

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/health` | 서버 상태 확인 |
| `POST` | `/api/v1/reviews/analyze` | 강의평 NLP 분석 |
| `POST` | `/api/v1/recommend` | 개인 맞춤형 교양 과목 추천 |

**Recommendation API**

[https://gdgoc-recommendation-api.onrender.com/docs](https://gdgoc-recommendation-api.onrender.com/docs)

추천 API는 설문 응답(`answers`), 중요도(`importance_weights`), 회피 항목(`avoidances`), 강의평 집계 데이터(`nlp_response`)를 활용합니다.

응답에는 과목·분반·교수 식별자와 함께 `rank`, `match_score`, `reason`, `cautions`가 포함됩니다.

---

## ☁️ Deployment

- **AI Recommendation API:** Render
- **Backend Integration:** Spring Boot REST API
- **Frontend:** React

[🚀 서비스 체험하기](https://fe-nine-rust.vercel.app/) | [📖 Swagger 문서](https://gdgoc-recommendation-api.onrender.com/docs)

---

**GDGoC Toy Project — AI Team**

*강의평을 분석하고, 나에게 맞는 수업을 발견하는 경험을 만듭니다.*
