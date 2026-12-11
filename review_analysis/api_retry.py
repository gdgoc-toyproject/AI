import time
from contextvars import ContextVar

request_rate_limit_headers = ContextVar(
    "request_rate_limit_headers",
    default=None
)
from openai import (
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
    InternalServerError,
)


def print_rate_limits(headers):
    keys = [
        "x-ratelimit-limit-tokens",
        "x-ratelimit-remaining-tokens",
        "x-ratelimit-reset-tokens",
        "x-ratelimit-limit-project-tokens",
        "x-ratelimit-remaining-project-tokens",
        "x-ratelimit-reset-project-tokens",
        "retry-after",
        "retry-after-ms",
    ]

    captured = request_rate_limit_headers.get()

    if captured is not None:
        captured.clear()
        captured.update({
            key: str(headers.get(key))
            for key in keys
            if headers.get(key) is not None
        })

    print("===== API RATE LIMIT INFO =====")
    for key in keys:
        print(f"{key}: {headers.get(key, 'N/A')}")
    print("===============================")


def call_api_with_retry(client, **kwargs):
    """일시적인 API 오류 발생 시 최대 3회 재시도한다."""
    max_attempts = 3

    for attempt in range(1, max_attempts + 1):
        try:
            raw = client.responses.with_raw_response.create(**kwargs)
            print_rate_limits(raw.headers)
            return raw.parse()

        except RateLimitError as error:
            import json

            body = error.body
            if isinstance(body, dict):
                body = body.get("error", body)

            details = body if isinstance(body, dict) else {}

            print("===== OPENAI ERROR DETAILS =====", flush=True)
            print(json.dumps({
                "error.type": details.get("type", getattr(error, "type", None)),
                "error.code": details.get("code", getattr(error, "code", None)),
                "error.message": details.get("message", str(error)),
                "x-request-id": error.response.headers.get("x-request-id")
            }, ensure_ascii=True, indent=4), flush=True)
            print("================================", flush=True)
            print_rate_limits(error.response.headers)
            print("OpenAI API rate limit exceeded.")
            raise

        except (
            APIConnectionError,
            APITimeoutError,
            InternalServerError,
        ) as error:
            if attempt == max_attempts:
                print(f"API 호출 실패: {max_attempts}회 시도 후 중단")
                raise

            wait_seconds = 2 ** attempt
            print(f"API 호출 실패 ({attempt}/{max_attempts}): {error}")
            print(f"{wait_seconds}초 후 재시도합니다.")
            time.sleep(wait_seconds)