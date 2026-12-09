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
import re
import time
import urllib.error
import urllib.request

API = "https://openrouter.ai/api/v1/chat/completions"
CLIENT_ERRORS = (400, 401, 402, 403)


def api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set; source env.sh")
    return key


def ask(model: str, system: str, user: str, max_tokens: int = 1000, attempts: int = 5) -> str:
    return ask_messages(model, [{"role": "system", "content": system}, {"role": "user", "content": user}], max_tokens, attempts)


def ask_messages(model: str, messages: list[dict[str, str]], max_tokens: int = 1000, attempts: int = 5) -> str:
    body = json.dumps({"model": model, "temperature": 0, "max_tokens": max_tokens, "messages": messages}).encode()
    request = urllib.request.Request(
        API, data=body, headers={"Authorization": f"Bearer {api_key()}", "Content-Type": "application/json"}
    )
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                reply = json.loads(response.read())
            return reply["choices"][0]["message"]["content"] or ""
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError) as error:
            status = getattr(error, "code", None)
            if status in CLIENT_ERRORS or attempt == attempts - 1:
                raise RuntimeError(f"{model}: request failed ({status or type(error).__name__})") from None
            time.sleep(5 * 2**attempt)
    raise AssertionError("unreachable")


def first_json_object(text: str) -> dict:
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match is None:
        raise ValueError(f"no JSON object in reply: {text[:200]!r}")
    return json.loads(match.group(0))


def ask_json(model: str, system: str, user: str, max_tokens: int = 1000, attempts: int = 3) -> dict:
    """Asks again when the reply has no parseable JSON object."""
    for attempt in range(attempts):
        reply = ask(model, system, user, max_tokens)
        try:
            return first_json_object(reply)
        except (ValueError, json.JSONDecodeError):
            if attempt == attempts - 1:
                raise
    raise AssertionError("unreachable")
