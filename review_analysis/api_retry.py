import time
from openai import (
    APIConnectionError,
    APITimeoutError,
    RateLimitError,
    InternalServerError,
)


def call_api_with_retry(client, **kwargs):
    """일시적인 API 오류 발생 시 최대 3회 재시도한다."""
    max_attempts = 3

    for attempt in range(1, max_attempts + 1):
        try:
            return client.responses.create(**kwargs)

        except RateLimitError:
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