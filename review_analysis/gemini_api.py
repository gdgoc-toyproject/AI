import os
import json
import time
import math
import re
import random
import urllib.request
import urllib.error
from types import SimpleNamespace
from .api_retry import print_rate_limits


class GeminiAPIError(Exception):
    pass


class GeminiRateLimitError(GeminiAPIError):
    pass


def call_gemini_with_retry(client, **kwargs):
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()

    if not api_key:
        raise GeminiAPIError("GEMINI_API_KEY is not configured.")

    payload = {
        "systemInstruction": {
            "parts": [{"text": kwargs["instructions"]}]
        },
        "contents": [{
            "parts": [{"text": kwargs["input"]}]
        }],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseJsonSchema": kwargs["text"]["format"]["schema"]
        }
    }

    model = kwargs["model"]

    request = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key
        },
        method="POST"
    )

    for attempt in range(1, 4):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                result = json.load(response)
                print_rate_limits(response.headers)

        except urllib.error.HTTPError as error:
            try:
                body = json.loads(error.read().decode("utf-8"))
                details = body.get("error", {})
            except (ValueError, AttributeError):
                details = {}

            headers = {
                key.lower(): value
                for key, value in error.headers.items()
            }

            for detail in details.get("details", []) or []:
                delay = detail.get("retryDelay", "")
                match = re.fullmatch(r"(\d+(?:\.\d+)?)s", delay)
                if match and "retry-after" not in headers:
                    headers["retry-after"] = str(
                        math.ceil(float(match.group(1)))
                    )

            print_rate_limits(headers)

            message = str(details.get("message", error.reason))
            message = message.replace(api_key, "[REDACTED]")

            print("===== GEMINI ERROR DETAILS =====", flush=True)
            print("HTTP STATUS:", error.code, flush=True)
            print("ERROR STATUS:", details.get("status"), flush=True)
            print("ERROR MESSAGE:", message, flush=True)
            print("================================", flush=True)

            if error.code == 429:
                raise GeminiRateLimitError(
                    "Gemini API rate limit exceeded."
                ) from None

            if error.code not in (500, 502, 503, 504) or attempt == 3:
                raise GeminiAPIError(
                    f"Gemini API HTTP {error.code}"
                ) from None

            time.sleep(2 ** attempt + random.random())
            continue

        except (urllib.error.URLError, TimeoutError):
            if attempt == 3:
                raise GeminiAPIError(
                    "Gemini API connection failed."
                ) from None

            time.sleep(2 ** attempt + random.random())
            continue

        except ValueError:
            raise GeminiAPIError(
                "Invalid Gemini response."
            ) from None

        candidates = result.get("candidates", [])

        if not candidates:
            raise GeminiAPIError("Gemini returned no candidates.")

        candidate = candidates[0]

        if candidate.get("finishReason") != "STOP":
            raise GeminiAPIError(
                "Gemini response did not finish normally."
            )

        output = "".join(
            part.get("text", "")
            for part in candidate.get("content", {}).get("parts", [])
            if not part.get("thought")
        )

        try:
            json.loads(output)
        except ValueError:
            raise GeminiAPIError(
                "Gemini returned invalid JSON."
            ) from None

        print("===== GEMINI USAGE =====", flush=True)
        print("MODEL:", result.get("modelVersion"), flush=True)
        print(json.dumps(result.get("usageMetadata", {})), flush=True)
        print("========================", flush=True)

        return SimpleNamespace(output_text=output)
