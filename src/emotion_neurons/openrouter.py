"""Chat completions from cheap models on OpenRouter, for judges that label or review neurons.

- The key comes from `$OPENROUTER_API_KEY` (set in the machine's env.sh, never committed).
- `ask` retries network errors, rate limits and server errors with backoff. Client errors (400-403) fail at once:
  a retry cannot fix a bad request or a bad key.
- `ask_json` asks for a JSON object and parses the first {...} of the reply. Models often wrap JSON in a code fence
  or add a sentence around it.
- Ported from the archived `judge.py` (branch `archive`).
"""

import json
import os
import time
import urllib.error
import urllib.request

API = "https://openrouter.ai/api/v1/chat/completions"
CLIENT_ERRORS = (400, 401, 402, 403)


class JudgeRefused(RuntimeError):
    """The model declined the request (finish reason `content_filter` or `refusal`); a retry gives the same answer."""


def refused(choice: dict) -> bool:
    return not choice["message"].get("content") and (
        choice.get("finish_reason") == "content_filter" or choice.get("native_finish_reason") == "refusal"
    )


def api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set; source env.sh")
    return key


def messages(system: str, user: str) -> list[dict]:
    """An empty system prompt is left out: some providers reject an empty system message."""
    user_message = [{"role": "user", "content": user}]
    return user_message if not system else [{"role": "system", "content": system}, *user_message]


def ask(model: str, system: str, user: str, max_tokens: int = 1000, attempts: int = 5) -> str:
    body = json.dumps(
        {
            "model": model,
            "temperature": 0,
            "max_tokens": max_tokens,
            "messages": messages(system, user),
        }
    ).encode()
    request = urllib.request.Request(
        API, data=body, headers={"Authorization": f"Bearer {api_key()}", "Content-Type": "application/json"}
    )
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                reply = json.loads(response.read())
            choice = reply["choices"][0]
            if refused(choice):
                raise JudgeRefused(f"{model} declined the request")
            return choice["message"]["content"] or ""
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError) as error:
            status = getattr(error, "code", None)
            if status in CLIENT_ERRORS or attempt == attempts - 1:
                raise RuntimeError(f"{model}: request failed ({status or type(error).__name__})") from None
            time.sleep(5 * 2**attempt)
    raise AssertionError("unreachable")


def first_json_object(text: str) -> dict:
    """The first complete {...} of a reply; text or a second object after it is ignored."""
    start = text.find("{")
    if start < 0:
        raise ValueError(f"no JSON object in reply: {text[:200]!r}")
    obj, _ = json.JSONDecoder().raw_decode(text, start)
    return obj


def ask_json(model: str, system: str, user: str, max_tokens: int = 1000, attempts: int = 3) -> dict:
    """Asks again when the reply has no parseable JSON object, with twice the tokens each time.

    - A reasoning model's reasoning counts against `max_tokens`; at temperature 0 a retry with the same limit runs
      out again, and the reply comes back empty.
    """
    for attempt in range(attempts):
        reply = ask(model, system, user, max_tokens * 2**attempt)
        try:
            return first_json_object(reply)
        except (ValueError, json.JSONDecodeError):
            if attempt == attempts - 1:
                raise
    raise AssertionError("unreachable")
