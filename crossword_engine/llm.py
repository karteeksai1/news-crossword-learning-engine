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

    def json(self, system: str, user: str, *, max_tokens: int = 3500) -> dict:
        payload = json.dumps({
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": {"type": "json_object"},
            "temperature": 0.2,
            "max_completion_tokens": max_tokens,
        }).encode()
        context = ssl.create_default_context(cafile=certifi.where()) if certifi else ssl.create_default_context()
        for attempt in range(4):
            request = urllib.request.Request(ENDPOINT, data=payload, headers={
                "Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
                "User-Agent": "curl/8.7.1"}, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=90, context=context) as response:
                    result = json.load(response)
                return json.loads(result["choices"][0]["message"]["content"])
            except urllib.error.HTTPError as exc:
                if exc.code not in (429, 500, 502, 503) or attempt == 3:
                    # The HTTP body can contain echoed prompt data; do not log it.
                    raise RuntimeError(f"Groq API returned HTTP {exc.code}") from None
                time.sleep(2 ** (attempt + 1))
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                if attempt == 3:
                    raise RuntimeError(f"Groq returned invalid JSON: {type(exc).__name__}") from None
                time.sleep(1)
        raise RuntimeError("Groq request failed")
