import asyncio

import httpx
import pytest

from compliance_planner.llm import (
    LLMClient,
    LLMProviderError,
    LLMRateLimited,
    LLMRequestError,
    LLMTimeout,
    ModelConfig,
    extract_json_object,
    load_models_config,
)


def _cfg(api: str, **kw) -> ModelConfig:
    return ModelConfig(
        id=f"{api}-test",
        api=api,
        base_url="https://example.test/v1",
        api_key_env="TEST_KEY",
        model="m",
        price_input_per_m=1.0,
        price_output_per_m=2.0,
        requests_per_minute=60,
        tokens_per_minute=100000,
        **kw,
    )


def _run(handler, cfg: ModelConfig):
    async def go():
        async with LLMClient(transport=httpx.MockTransport(handler)) as client:
            return await client.complete(cfg, "sys", "usr")

    return asyncio.run(go())


def test_extract_json_strips_think_and_fences() -> None:
    raw = '<think>reasoning {ignored}</think>\n```json\n{"a": {"b": 1}}\n```'
    assert extract_json_object(raw) == {"a": {"b": 1}}


def test_openai_adapter_sends_auth_and_extra_headers(monkeypatch) -> None:
    monkeypatch.setenv("TEST_KEY", "secret")
    monkeypatch.setenv("PROXY_KEY", "pk")

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://example.test/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer secret"
        assert request.headers["X-Gateway-Key"] == "pk"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "hi"}}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
            },
        )

    r = _run(handler, _cfg("openai", headers_env={"X-Gateway-Key": "PROXY_KEY"}))
    assert (r.text, r.input_tokens, r.output_tokens) == ("hi", 1000, 500)
    assert r.cost_usd == pytest.approx((1000 * 1.0 + 500 * 2.0) / 1e6)


def test_anthropic_adapter(monkeypatch) -> None:
    monkeypatch.setenv("TEST_KEY", "secret")

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://example.test/v1/messages"
        assert request.headers["x-api-key"] == "secret"
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "hi"}],
                "usage": {"input_tokens": 12, "output_tokens": 4},
            },
        )

    r = _run(handler, _cfg("anthropic"))
    assert (r.text, r.input_tokens, r.output_tokens) == ("hi", 12, 4)


@pytest.mark.parametrize(
    ("status", "exc"),
    [(429, LLMRateLimited), (503, LLMProviderError), (401, LLMRequestError)],
)
def test_http_errors_are_typed(status: int, exc: type) -> None:
    with pytest.raises(exc):
        _run(lambda _r: httpx.Response(status, text="nope"), _cfg("openai"))


def test_timeout_is_typed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(LLMTimeout):
        _run(handler, _cfg("openai"))


def test_load_models_config_reads_headers_env(tmp_path) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(
        """
models:
  - id: x
    api: openai
    base_url: https://h/v1/
    api_key_env: K
    model: m
    price_per_million_tokens: {input: 0.1, output: 0.2}
    limits: {requests_per_minute: 5, tokens_per_minute: 50}
    headers_env: {X-Gateway-Key: GATEWAY_KEY}
"""
    )
    [m] = load_models_config(path)
    assert m.base_url == "https://h/v1"
    assert m.headers_env == {"X-Gateway-Key": "GATEWAY_KEY"}
