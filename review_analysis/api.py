import re
from fastapi import FastAPI, HTTPException, Response
from .api_retry import request_rate_limit_headers
from openai import RateLimitError
from .gemini_api import GeminiRateLimitError, GeminiAPIError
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
def analyze(request: AnalysisRequest, response: Response = None):
    reviews = [
        review.model_dump()
        for review in request.reviews
    ]

    captured = {}
    token = request_rate_limit_headers.set(captured)

    try:
        analysis_result = analyze_reviews(reviews)

        aggregated_result = aggregate_reviews(
            reviews,
            analysis_result
        )

        if response is not None:
            response.headers.update(captured)

        return {
            "message": "강의평 분석 및 집계가 완료되었습니다.",
            "analysis_results": analysis_result["results"],
            "aggregated_results": aggregated_result["results"],
            "correction_logs": analysis_result["correction_logs"]
        }

    except GeminiRateLimitError:
        raise HTTPException(
            status_code=429,
            detail="Gemini API rate limit exceeded. Please retry later.",
            headers=dict(captured)
        )

    except GeminiAPIError:
        raise HTTPException(
            status_code=502,
            detail="Gemini API request failed."
        )

    except RateLimitError as error:
        headers = dict(captured)

        if "retry-after" not in headers:
            match = re.search(
                r"Please try again in\s+((?:\d+(?:\.\d+)?[dhms])+)",
                str(error)
            )
            if match:
                headers["x-ai-retry-in"] = match.group(1)

        raise HTTPException(
            status_code=429,
            detail="OpenAI API rate limit exceeded. Please retry later.",
            headers=headers
        )

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )

    finally:
        request_rate_limit_headers.reset(token)
