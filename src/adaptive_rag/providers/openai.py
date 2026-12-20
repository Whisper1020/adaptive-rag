"""Adapter for the official OpenAI Responses endpoint."""

from contextvars import ContextVar

import httpx

# Per-task usage avoids subtracting a shared counter across concurrent requests.
request_tokens: ContextVar[int | None] = ContextVar("request_tokens", default=None)

ENDPOINT = "https://api.openai.com/v1/responses"
MODEL = "gpt-6.2-sol"


class OpenAIResponses:
    model_name = MODEL

    def __init__(
        self, api_key: str, *, transport: httpx.AsyncBaseTransport | None = None
    ):
        if not api_key.strip():
            raise ValueError("请设置 OPENAI_API_KEY 或使用 --retrieve-only")
        self._key = api_key.strip()
        self._transport = transport
        self.total_tokens = 0
        self.last_usage = {}

    async def generate(self, system: str, user: str) -> str:
        request_tokens.set(None)
        self.last_usage = {}
        body = {
            "model": MODEL,
            "store": False,
            "max_output_tokens": 1600,
            "reasoning": {"effort": "low"},
            "input": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "text": {"format": {"type": "json_object"}},
        }
        async with httpx.AsyncClient(
            transport=self._transport,
            follow_redirects=False,
            timeout=httpx.Timeout(60, connect=12),
        ) as client:
            try:
                result = await client.post(
                    ENDPOINT,
                    json=body,
                    headers={"Authorization": "Bearer " + self._key},
                )
            except httpx.HTTPError as exc:
                raise RuntimeError(
                    f"OpenAI 网络请求失败 ({type(exc).__name__})"
                ) from None
        if result.status_code != 200:
            raise RuntimeError(f"OpenAI 请求失败 (HTTP {result.status_code})")
        try:
            payload = result.json()
            if payload["status"] != "completed" or not payload["model"].startswith(
                MODEL
            ):
                raise ValueError()
            text = "".join(
                part["text"]
                for item in payload["output"]
                if item["type"] == "message"
                for part in item["content"]
                if part["type"] == "output_text"
            )
            if not text.strip():
                raise ValueError()
            stats = payload.get("usage") or {}
            self.last_usage = {
                k: stats.get(k) for k in ("input_tokens", "output_tokens")
            }
            usage = stats.get("total_tokens")
            if isinstance(usage, int) and usage >= 0:
                request_tokens.set(usage)
                self.total_tokens += usage
            return text
        except (ValueError, KeyError, TypeError, AttributeError):
            raise RuntimeError("OpenAI 响应不完整或模型不匹配") from None
