"""Small Groq JSON-mode client; no credentials are written to disk."""

from __future__ import annotations

import json
import os
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path

try:
    import certifi
except ImportError:
    certifi = None

ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"


class Groq:
    def __init__(self, model: str | None = None):
        local = {}
        env_file = Path(__file__).resolve().parent.parent / ".env"
        if env_file.exists():
            for line in env_file.read_text(encoding="utf-8").splitlines():
                if line.lstrip().startswith("#") or "=" not in line:
                    continue
                name, value = line.split("=", 1)
                local[name.strip()] = value.strip().strip("\"'")
        self.key = os.getenv("GROQ_API_KEY") or local.get("GROQ_API_KEY")
        if not self.key:
            raise RuntimeError("Set GROQ_API_KEY in your shell or a local ignored .env file")
        self.model = model or os.getenv("GROQ_MODEL") or local.get("GROQ_MODEL", "openai/gpt-oss-20b")
        self._recent_tokens = []
        self.request_count = 0

    def json(self, system: str, user: str, *, max_tokens: int = 3500, schema: dict | None = None) -> dict:
        response_format = ({"type": "json_schema", "json_schema": {"name": "crossword_output",
                            "strict": True, "schema": schema}} if schema else {"type": "json_object"})
        arguments = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": response_format,
            "temperature": 0.2,
            "max_completion_tokens": max_tokens,
        }
        if self.model.startswith("openai/gpt-oss-"):
            arguments["reasoning_effort"] = "low"
        payload = json.dumps(arguments).encode()
        context = ssl.create_default_context(cafile=certifi.where()) if certifi else ssl.create_default_context()
        estimated = (len(system) + len(user)) // 3 + max_tokens
        if estimated > 7200:
            raise RuntimeError("Groq prompt is too large for this account's per-minute token limit")
        for attempt in range(8):
            now = time.monotonic()
            self._recent_tokens = [(when, count) for when, count in self._recent_tokens if now - when < 62]
            while self._recent_tokens and sum(count for _, count in self._recent_tokens) + estimated > 7000:
                time.sleep(max(1, 63 - (time.monotonic() - self._recent_tokens[0][0])))
                now = time.monotonic()
                self._recent_tokens = [(when, count) for when, count in self._recent_tokens if now - when < 62]
            request = urllib.request.Request(ENDPOINT, data=payload, headers={
                "Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
                "User-Agent": "curl/8.7.1"}, method="POST")
            try:
                self.request_count += 1
                with urllib.request.urlopen(request, timeout=90, context=context) as response:
                    result = json.load(response)
                used = result.get("usage", {}).get("total_tokens", estimated)
                self._recent_tokens.append((time.monotonic(), used))
                return json.loads(result["choices"][0]["message"]["content"])
            except urllib.error.HTTPError as exc:
                try:
                    message = json.loads(exc.read(2000)).get("error", {}).get("message", "")
                except (json.JSONDecodeError, AttributeError):
                    message = ""
                if exc.code == 429 and "requests per day" in str(message).lower():
                    raise RuntimeError("Groq daily request limit reached; resume live testing after the daily reset") from None
                if exc.code == 400 and "Failed to validate JSON" in str(message) and attempt < 3:
                    time.sleep(2 + attempt)
                    continue
                if exc.code not in (429, 500, 502, 503) or attempt == 7:
                    # Avoid echoing prompts or credentials from an unexpected error body.
                    message = str(message).replace(self.key, "[REDACTED]")[:180]
                    raise RuntimeError(f"Groq API returned HTTP {exc.code}: {message}") from None
                delay = exc.headers.get("retry-after")
                try:
                    seconds = float(delay) if delay else 20.0
                except ValueError:
                    seconds = 20.0
                time.sleep(max(5.0, min(65.0, seconds)))
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                if attempt == 7:
                    raise RuntimeError(f"Groq returned invalid JSON: {type(exc).__name__}") from None
                time.sleep(1)
        raise RuntimeError("Groq request failed")
