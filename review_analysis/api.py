from fastapi import FastAPI, HTTPException
from openai import RateLimitError
from pydantic import BaseModel
from typing import Optional
from .course_review_aggregator import aggregate_reviews
from .review_analysis_service import analyze_reviews


app = FastAPI(
    title="GDGoC 강의평 분석 API",
    description="AI 강의평 분석 및 분반별 특성 집계 API",
    version="1.0.0"
)


class Review(BaseModel):
    review_id: str
    course_id: int
    section_id: Optional[int] = None
    professor_id: Optional[int] = None
    content: str


class AnalysisRequest(BaseModel):
    reviews: list[Review]


@app.get("/")
def root():
    return {
        "message": "GDGoC 강의평 분석 API 서버가 실행 중입니다."
    }

@app.post("/api/v1/reviews/analyze")
def analyze(request: AnalysisRequest):
    reviews = [
        review.model_dump()
        for review in request.reviews
    ]

    try:
        analysis_result = analyze_reviews(reviews)

        aggregated_result = aggregate_reviews(
            reviews,
            analysis_result
        )

        return {
            "message": "강의평 분석 및 집계가 완료되었습니다.",
            "analysis_results": analysis_result["results"],
            "aggregated_results": aggregated_result["results"],
            "correction_logs": analysis_result["correction_logs"]
        }

    except RateLimitError:
        raise HTTPException(
            status_code=429,
            detail="OpenAI API rate limit exceeded. Please retry later."
        )

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

