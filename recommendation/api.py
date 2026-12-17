"""HTTP adapter for the A–G recommender."""

import json
import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .ag_recommender import AVOIDANCE_LABELS, recommend_ag
from .course_features import convert_nlp_response
from .survey_scoring import IMPORTANCE_KEYS, QUESTION_KEYS, score_importance, score_preferences


# Provisional dimension-major order. Confirm against the final questionnaire.
SURVEY_ID_MAP = dict(enumerate(QUESTION_KEYS, start=1))
IMPORTANCE_ID_MAP = dict(enumerate(IMPORTANCE_KEYS, start=1))
DEFAULT_TOP_N = 5
LOGGER = logging.getLogger(__name__)
Rating = Annotated[int, Field(strict=True, ge=1, le=5)]
AvoidanceCode = Literal[
    "PRESENTATION", "TEAM_PROJECT", "WEEKLY_ASSIGNMENT", "EXAM_HEAVY", "STRICT_ATTENDANCE"
]
NlpProvider = Callable[[], dict]


class SurveyAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question_id: Annotated[int, Field(strict=True, ge=1, le=len(SURVEY_ID_MAP))]
    answer: Rating


class ImportanceAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question_id: Annotated[int, Field(strict=True, ge=1, le=len(IMPORTANCE_ID_MAP))]
    weight: Rating


class RecommendRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    user_id: Annotated[int, Field(strict=True)]
    answers: Annotated[
        list[SurveyAnswer], Field(min_length=len(SURVEY_ID_MAP), max_length=len(SURVEY_ID_MAP))
    ]
    importance_weights: Annotated[
        list[ImportanceAnswer],
        Field(min_length=len(IMPORTANCE_ID_MAP), max_length=len(IMPORTANCE_ID_MAP)),
    ]
    avoidances: list[AvoidanceCode] = Field(
        default_factory=list,
        strict=True,
        description=(
            "Optional avoidance codes. Matching NLP review counts apply 7.5 points for 1–4 reviews "
            "or 15 points for 5 or more, capped at 30 total before ranking."
        ),
        json_schema_extra={"uniqueItems": True},
    )
    nlp_response: dict | None = Field(
        default=None,
        description=(
            "Optional NLP response object with analysis_results and aggregated_results. "
            "An object takes precedence over the configured provider; null or omission uses the provider."
        ),
    )

    @field_validator("answers", "importance_weights")
    @classmethod
    def unique_question_ids(cls, entries):
        if len({entry.question_id for entry in entries}) != len(entries):
            raise ValueError("question_id must be unique within each list")
        return entries

    @field_validator("avoidances")
    @classmethod
    def unique_avoidances(cls, codes):
        if len(set(codes)) != len(codes):
            raise ValueError("avoidance codes must be unique")
        return codes


class Recommendation(BaseModel):
    course_id: int
    section_id: int | None
    professor_id: int | None
    rank: int = Field(ge=1)
    match_score: float = Field(ge=0, le=100)
    reason: str
    cautions: list[str]


class RecommendResponse(BaseModel):
    recommendations: list[Recommendation]


class DataError(BaseModel):
    detail: str


def _load_configured_nlp() -> dict:
    path = os.getenv("RECOMMENDATION_NLP_JSON_PATH")
    if not path:
        raise HTTPException(status_code=503, detail="Course data source is not configured")
    with Path(path).open(encoding="utf-8-sig") as source:
        return json.load(source)


def get_nlp_provider() -> NlpProvider:
    """Dependency boundary for substituting the agreed NLP data source."""
    return _load_configured_nlp


def _get_candidates(nlp_response: dict | None, provider: NlpProvider) -> list[dict]:
    if nlp_response is not None:
        try:
            return convert_nlp_response(nlp_response)["preferred_results"]
        except (ValueError, OverflowError) as exc:
            raise HTTPException(
                status_code=422,
                detail=[{
                    "loc": ["body", "nlp_response"],
                    "msg": str(exc),
                    "type": "value_error",
                }],
            ) from exc

    try:
        return convert_nlp_response(provider())["preferred_results"]
    except (OSError, ValueError, OverflowError) as exc:
        LOGGER.warning("Course data load failed (%s)", type(exc).__name__)
        raise HTTPException(status_code=503, detail="Course data is unavailable or invalid") from exc


def create_app(*, top_n: int | None = None) -> FastAPI:
    if top_n is None:
        top_n = int(os.getenv("RECOMMENDATION_TOP_N", str(DEFAULT_TOP_N)))
    if type(top_n) is not int or top_n < 1:
        raise ValueError("RECOMMENDATION_TOP_N must be a positive integer")

    app = FastAPI(title="GDGoC 교양 추천 API", version="1.0.0")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post(
        "/api/v1/recommend",
        response_model=RecommendResponse,
        responses={503: {"model": DataError, "description": "Course data unavailable or invalid"}},
    )
    def recommend(
        request: RecommendRequest,
        provider: Annotated[NlpProvider, Depends(get_nlp_provider)],
    ) -> RecommendResponse:
        student = score_preferences({
            SURVEY_ID_MAP[item.question_id]: item.answer for item in request.answers
        })
        weights = score_importance({
            IMPORTANCE_ID_MAP[item.question_id]: item.weight for item in request.importance_weights
        })

        candidates = _get_candidates(request.nlp_response, provider)
        ranked = recommend_ag(
            student, weights, candidates, top_n=top_n,
            avoid_items=request.avoidances, avoid_catalog=tuple(AVOIDANCE_LABELS),
        )["recommendations"]
        return RecommendResponse(recommendations=[
            Recommendation(
                course_id=row["course_id"],
                section_id=row["section_id"],
                professor_id=row["professor_id"],
                rank=row["rank"],
                match_score=row["match_score"],
                reason="\n".join(row["recommendation_reason"]),
                cautions=row["cautions"],
            )
            for row in ranked
        ])

    return app


app = create_app()
