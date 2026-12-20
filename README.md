<div align="center">

# 🎓 UNI:FIT | AI

### 나에게 딱 맞는 대학생활

**강의평 분석과 학습 성향 기반 개인 맞춤형 교양 과목 추천 서비스**

<br>

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![OpenAI](https://img.shields.io/badge/OpenAI-412991?style=for-the-badge&logo=openai&logoColor=white)
![Render](https://img.shields.io/badge/Render-111111?style=for-the-badge&logo=render&logoColor=white)

<br>

**GDGoC Toy Project | UNI:FIT AI Team**

[🌐 서비스 바로가기](https://fe-nine-rust.vercel.app/) · [📖 API Docs](https://gdgoc-recommendation-api.onrender.com/docs)

</div>

---

## 💜 About UNI:FIT

> **"내 성향에 딱 맞는 교양 수업은 무엇일까?"**

<strong>UNI:FIT(유니핏)</strong>은 학생의 학습 성향과 강의평에서 분석한 수업 운영 특성을 비교하여, 개인에게 적합한 교양 과목을 추천하는 서비스입니다.

단순한 강의 평점이나 인기보다는 **나에게 맞는 수업 방식**에 집중합니다.

본 저장소는 **UNI:FIT의 AI 전용 Repository**로, 다음 두 가지 핵심 기능을 담당합니다.

- **NLP Analysis:** 강의평에서 발표, 팀 프로젝트, 과제, 시험 등 수업 운영 특성 추출 및 집계
- **Recommendation System:** 사용자 설문과 강의 특성을 비교하여 추천 적합도, 추천 이유 및 주의사항 생성

Python과 FastAPI를 기반으로 구현하며, Spring Boot 백엔드와 REST API로 연동합니다.

<br>

## ✨ Key Features

| 기능 | 설명 |
|:---:|---|
| 📝 **강의평 NLP 분석** | 자연어 강의평에서 수업 운영 특성 추출 |
| 📊 **강의 특성 집계** | 과목·분반·교수별 분석 결과 통합 |
| 🧩 **학습 성향 분석** | 28개 설문 문항을 7가지 학습 성향으로 점수화 |
| 🎯 **맞춤형 강의 추천** | 성향 적합도와 중요도 가중치를 반영한 추천 |
| 🚫 **회피 항목 반영** | 발표·팀플·과제·시험 등 기피 요소에 따른 감점 |
| 💬 **추천 결과 설명** | 추천 이유 및 주의사항 자연어 생성 |

<br>

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| **Language** | Python 3.12 |
| **NLP** | OpenAI API, Text Analysis |
| **Recommendation** | Rule-based Scoring, Weighted Similarity |
| **Backend API** | FastAPI, Pydantic, Uvicorn |
| **Integration** | REST API, JSON, Spring Boot |
| **Deployment** | Render |
| **Testing** | unittest, FastAPI TestClient |
| **Collaboration** | Git, GitHub |

<br>

## 🔄 AI Pipeline

```text
강의평 데이터                         사용자 설문
      │                                  │
      ▼                                  ▼
┌────────────────────┐       ┌────────────────────┐
│    NLP Analysis    │       │  Survey Scoring    │
│                    │       │                    │
│  강의평 특성 추출   │       │  28개 설문 점수화  │
│  후기 근거 집계     │       │  A~G 성향 분석     │
│  교수·분반별 통합   │       │  중요도·회피 선택  │
└─────────┬──────────┘       └─────────┬──────────┘
          │                            │
          └────────────┬───────────────┘
                       ▼
             ┌────────────────────┐
             │  Recommendation    │
             │                    │
             │  강의 성향 점수화   │
             │  가중 적합도 계산   │
             │  회피 항목 감점     │
             │  추천 순위 산출     │
             └──────────┬─────────┘
                        ▼
              추천 이유 · 주의사항
                        ▼
                    FastAPI
                        ▼
                 Spring Boot
                        ▼
                    Frontend
```

<br>

## 👩‍💻 Roles & Responsibilities

| Member | Role | Responsibilities |
|---|---|---|
| **남정현** | NLP Analysis | 강의평 분석, 수업 특성 추출, 후기 근거 및 회피 항목 집계 |
| **배재경** | Recommendation | 설문 성향 점수화, 적합도 계산, 추천 알고리즘, 추천 이유·주의사항 생성, FastAPI |
| **AI Team** | Integration | NLP 데이터와 추천 알고리즘 연동, API 데이터 구조 협의, 통합 테스트 및 배포 |

<br>

## 🧠 Core Implementation

### 01. NLP 기반 강의평 분석

**담당: 남정현**

강의평에 포함된 자연어 정보를 분석하여 수업의 실제 운영 특성을 구조화합니다.

#### ① 강의 운영 특성 추출

강의평에서 추천에 활용할 수 있는 특성을 추출합니다.

| 분석 영역 | 주요 특성 |
|---|---|
| **수업 참여** | 발표, 토론 |
| **협업 활동** | 팀 프로젝트, 조별 과제 |
| **평가 방식** | 시험 중심, 과제 중심, 혼합 평가 |
| **수업 방식** | 이론·실습, 수업 운영 |
| **교수자 소통** | 질문 응답, 피드백 |
| **학습 부담** | 난이도, 학습량, 진도 속도 |

각 특성에 대해 다음 정보를 관리합니다.

- **존재 여부:** `present`, `absent`, `unknown`
- **활동 빈도:** `low`, `medium`, `high`, `unknown`
- **후기 근거:** 특성 판단에 사용한 텍스트
- **추출 결과:** 수업 운영 특성을 구조화한 JSON

확인되지 않은 정보는 임의로 추측하지 않고 `unknown`으로 처리합니다.

#### ② 강의평 분석 결과 집계

개별 강의평에서 추출한 결과를 과목·분반·교수 단위로 집계합니다.

- 동일 강의에 대한 여러 후기의 특성 분포 계산
- 존재 여부 및 빈도별 후기 수 집계
- 동일 후기의 중복 집계 방지
- 과목·분반·교수별 분석 결과 구분
- 분석 근거가 부족한 데이터 별도 표시

추천 알고리즘이 활용하는 주요 데이터 구조는 다음과 같습니다.

| Field | Description |
|---|---|
| `analysis_results` | 개별 강의평 분석 결과 |
| `aggregated_results` | 강의별 통합 분석 결과 |
| `features` | 수업 운영 특성 및 빈도 분포 |
| `avoidance_counts` | 회피 항목과 관련된 후기 수 |
| `insufficient_data` | 분석 데이터 부족 여부 |

#### ③ 회피 항목 분석

사용자가 기피하는 수업 요소를 추천 점수에 반영할 수 있도록 관련 후기 근거를 분석합니다.

**지원 항목**

- 발표 (`PRESENTATION`)
- 팀 프로젝트 (`TEAM_PROJECT`)
- 정기 과제 (`WEEKLY_ASSIGNMENT`)
- 시험 부담 (`EXAM_HEAVY`)
- 엄격한 출석 (`STRICT_ATTENDANCE`)

특히 정기 과제와 시험 부담에 대해서는 명시적인 표현을 추가로 분석합니다.

- "과제를 매주 제출해야 합니다."
- "시험 비중이 매우 높습니다."
- "시험 범위가 넓어서 부담이 큽니다."

부정 표현과 불확실한 표현을 구분하여 해당 활동이 실제로 존재한다는 근거가 없는 경우 잘못 집계되지 않도록 보완했습니다.

#### ④ 분석 결과의 추천 시스템 연동

분석 결과를 JSON 형태로 제공하여 추천 알고리즘에서 강의 특성 점수와 회피 항목 감점을 계산하도록 연결합니다.

단순한 긍정·부정 감성 평가가 아니라 **강의 운영 방식에 대한 객관적인 특징 추출**에 초점을 맞췄습니다.

---

### 02. 학습 성향 기반 개인 맞춤형 추천

**담당: 배재경**

사용자의 학습 성향과 NLP로 분석한 강의 특성을 비교하여 적합도를 산출하고 개인화된 추천 결과를 생성합니다.

#### ① 학습 성향 점수화

28개 설문 문항을 7가지 학습 성향(A~G)으로 구분하고 역문항 처리 및 중요도 가중치를 적용합니다.

| Dimension | 학습 성향 |
|---|---|
| **A** | 발표·토론 |
| **B** | 협업 방식 |
| **C** | 평가 방식 |
| **D** | 이론·실습 방식 |
| **E** | 교수자 소통 |
| **F** | 학습 부담 |
| **G** | 수업 운영 방식 |

- 차원별 4개 설문 문항으로 구성
- 역문항 점수 변환
- 7개 중요도 문항을 통한 사용자별 가중치 적용

#### ② 강의 특성 점수 변환

NLP의 분석 결과를 학생 설문과 비교할 수 있도록 A-G 차원의 1-5점 점수로 변환합니다.

- 수업 특성의 빈도 및 값 분포 활용
- 유효한 후기 근거를 기반으로 점수 계산
- 분석 근거가 없는 항목은 계산에서 제외
- 과목·분반·교수별 강의 성향 점수 생성

#### ③ 가중 적합도 계산

학생의 성향 점수와 강의 성향 점수를 비교합니다.

**차원별 적합도**

`100 - 25 × |학생 성향 점수 - 강의 성향 점수|`

**최종 추천 점수**

`중요도 가중 적합도 - 회피 항목 감점`

- 유효한 성향 차원의 가중 평균 계산
- 학생이 중요하게 생각하는 학습 요소에 높은 가중치 반영
- 회피 조건에 따른 감점 적용
- 점수 기준 내림차순 정렬
- 상위 5개 강의 추천

#### ④ 회피 항목 기반 감점

사용자가 선택한 회피 항목과 강의평의 실제 근거를 비교하여 점수를 조정합니다.

| 관련 후기 수 | 감점 |
|---|---:|
| 0건 또는 데이터 없음 | 0점 |
| 1~4건 | -7.5점 |
| 5건 이상 | -15점 |

여러 항목의 감점을 합산하되 누적 감점은 최대 30점으로 제한합니다.

회피 항목에 해당하더라도 강의를 무조건 제외하지 않고, 감점된 적합도를 기준으로 최종 순위를 결정합니다.

#### ⑤ 추천 이유 및 주의사항 생성

추천 결과에 대한 이해를 돕기 위해 적합도 계산에 사용한 항목을 자연어로 설명합니다.

**추천 이유 (`reason`)**

- 적합도가 높은 성향을 중심으로 생성
- 중요도가 높은 항목 우선 반영
- 높은 적합도의 항목이 부족한 경우 중립적인 설명 제공

**주의사항 (`cautions`)**

- 사용자 성향과 강의 특성의 차이가 큰 경우 생성
- 선택한 회피 항목과 관련된 후기 근거가 있는 경우 생성
- 사용자별·강의별로 독립적으로 계산
- 주의사항이 없는 경우 빈 배열(`[]`) 반환

예시:

> **추천 이유:** 학습 부담과 이론·실습 방식이 나의 학습 성향과 잘 맞아요.

> **주의사항:** 교수자 소통 면에서 내 학습 성향과 차이가 커요.

#### ⑥ 교수자·분반별 추천

동일 과목에서도 교수자와 분반에 따라 수업 방식이 달라질 수 있으므로 다음 식별자를 기준으로 추천 후보를 관리합니다.

- `course_id`
- `section_id`
- `professor_id`

분반별 데이터가 충분하면 해당 분반을 추천하고, 유효한 분반 데이터가 없는 경우 과목 단위 집계로 대체합니다.

동일 과목·교수자에 대한 불필요한 중복 추천을 방지합니다.

---

## 📁 Project Structure

```text
AI/
├── review_analysis/          # NLP 강의평 분석
│   ├── api.py
│   └── review_analysis_service.py
│
├── recommendation/           # 개인 맞춤형 추천
│   ├── api.py
│   ├── ag_recommender.py
│   ├── survey_scoring.py
│   └── course_features.py
│
├── data/
│   └── samples/              # 테스트 데이터
│
├── tests/                    # 단위 및 통합 테스트
├── requirements.txt
└── README.md
```

<br>

## 🚀 Getting Started

**1. Repository Clone**

```bash
git clone https://github.com/gdgoc-toyproject/AI.git
cd AI
```

**2. Install Dependencies**

Python 3.12 환경을 권장합니다.

```bash
python -m pip install -r requirements.txt
```

**3. Environment Variables**

NLP 분석 서버 실행 시 `OPENAI_API_KEY`를 설정합니다.

API 키와 인증 정보는 Git에 커밋하지 않습니다.

**4. Run NLP Server**

```bash
python -m uvicorn review_analysis.api:app --host 127.0.0.1 --port 8001
```

**5. Run Recommendation Server**

PowerShell 기준 로컬 샘플 데이터 실행 예시입니다.

```powershell
$env:RECOMMENDATION_NLP_JSON_PATH = "data/samples/nlp_response.json"

python -m uvicorn recommendation.api:app --host 127.0.0.1 --port 8000
```

**6. Run Tests**

```bash
python -m unittest discover -s tests -v
```

<br>

## 🔗 API Integration

AI 서비스는 FastAPI 기반 REST API를 통해 Spring Boot 백엔드와 연동됩니다.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | 추천 서버 상태 확인 |
| `POST` | `/api/v1/reviews/analyze` | 강의평 NLP 분석 |
| `POST` | `/api/v1/recommend` | 개인 맞춤형 교양 추천 |

NLP 분석 API와 추천 API는 별도 애플리케이션으로 실행합니다.

### Recommendation API

**Request**

| Field | Description |
|---|---|
| `user_id` | 사용자 ID |
| `answers` | 28개 설문 응답 |
| `importance_weights` | 7개 중요도 응답 |
| `avoidances` | 회피 항목 목록 |
| `nlp_response` | 강의평 NLP 집계 데이터 |

**Response**

```json
{
  "recommendations": [
    {
      "course_id": 1209,
      "section_id": 1,
      "professor_id": 15,
      "rank": 1,
      "match_score": 60.0,
      "reason": "강의 후기에서 확인된 이론·실습 방식 항목을 내 설문 응답과 비교했어요.",
      "cautions": [
        "과제가 정기적으로 나온다는 후기가 있어요.",
        "시험이 잦거나 비중이 높거나 부담이 크다는 후기가 있어요."
      ]
    }
  ]
}
```

위 JSON은 테스트용 응답 예시입니다.

<br>

## ☁️ Deployment

추천 AI 서버는 **Render**를 통해 배포했습니다.

| Service | URL |
|---|---|
| **Frontend** | https://fe-nine-rust.vercel.app |
| **Recommendation API** | https://gdgoc-recommendation-api.onrender.com |
| **Swagger Docs** | https://gdgoc-recommendation-api.onrender.com/docs |

<br>

---

<div align="center">

### 🎓 GDGoC Toy Project

**Find Your Class, Fit Your Style.**

Made with 💜 by **GDGoC AI Team**

</div>
