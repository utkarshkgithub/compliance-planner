import json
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


def test_billing_429_is_a_rejection_not_a_rate_limit() -> None:
    body = '{"error":"Plan credits cannot be applied to shared endpoint usage. Add a payment method or increase your spend limit"}'
    with pytest.raises(LLMRequestError) as info:
        _run(lambda _r: httpx.Response(429, text=body), _cfg("openai"))
    assert not isinstance(info.value, LLMRateLimited)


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


def test_sampling_comes_from_config_and_unset_values_are_not_sent() -> None:
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "x"}}], "usage": {}})

    _run(handler, _cfg("openai", temperature=0.6, top_p=0.95, seed=42))
    _run(handler, _cfg("openai"))
    assert (sent[0]["temperature"], sent[0]["top_p"], sent[0]["seed"]) == (0.6, 0.95, 42)
    assert not {"temperature", "top_p", "seed"} & sent[1].keys()


def test_load_models_config_reads_sampling(tmp_path) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(
        "models:\n  - {id: a, api: anthropic, base_url: u, api_key_env: K, model: m, price_per_million_tokens: {input: 0, output: 0}, limits: {requests_per_minute: 1, tokens_per_minute: 1},\n"
        "     sampling: {temperature: 0.6, seed: 7}}\n"
    )
    (cfg,) = load_models_config(path)
    assert (cfg.temperature, cfg.top_p, cfg.seed) == (0.6, None, 7)
    assert cfg.sampling() == {"temperature": 0.6}  # seed is not an Anthropic parameter


def test_extra_body_from_config_is_sent_as_is() -> None:
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "x"}}], "usage": {}})

    _run(handler, _cfg("openai", extra_body={"chat_template_kwargs": {"enable_thinking": False}}))
    assert sent[0]["chat_template_kwargs"] == {"enable_thinking": False}


def test_bad_models_config_gives_clear_errors(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="MODELS_CONFIG"):
        load_models_config(tmp_path / "missing.yaml")

    bad = tmp_path / "models.yaml"
    bad.write_text("models:\n  - {id: a, api: openai, model: m}\n")
    with pytest.raises(ValueError, match="base_url"):
        load_models_config(bad)

    dup = tmp_path / "dup.yaml"
    dup.write_text(
        "models:\n"
        "  - {id: a, api: openai, base_url: http://x/v1, model: m, price_per_million_tokens: {input: 0, output: 0}, limits: {requests_per_minute: 1, tokens_per_minute: 1}}\n"
        "  - {id: a, api: openai, base_url: http://y/v1, model: m, price_per_million_tokens: {input: 0, output: 0}, limits: {requests_per_minute: 1, tokens_per_minute: 1}}\n"
    )
    with pytest.raises(ValueError, match="duplicate model id 'a'"):
        load_models_config(dup)

    bad_limit = tmp_path / "limit.yaml"
    bad_limit.write_text(
        "models:\n  - {id: a, api: openai, base_url: http://x/v1, model: m, price_per_million_tokens: {input: 0, output: 0},"
        " limits: {requests_per_minute: 0, tokens_per_minute: 1}}\n"
    )
    with pytest.raises(ValueError, match="rate limits must be > 0"):
        load_models_config(bad_limit)

    no_price = tmp_path / "price.yaml"
    no_price.write_text("models:\n  - {id: a, api: openai, base_url: http://x/v1, model: m, limits: {requests_per_minute: 1, tokens_per_minute: 1}}\n")
    with pytest.raises(ValueError, match="price_per_million_tokens"):
        load_models_config(no_price)

    nan_price = tmp_path / "nan.yaml"
    nan_price.write_text(
        "models:\n  - {id: a, api: openai, base_url: http://x/v1, model: m, price_per_million_tokens: {input: .nan, output: 0},"
        " limits: {requests_per_minute: 1, tokens_per_minute: 1}}\n"
    )
    with pytest.raises(ValueError, match="finite"):
        load_models_config(nan_price)


def test_extra_body_cannot_override_the_reserved_max_tokens() -> None:
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "x"}}], "usage": {}})

    _run(handler, _cfg("openai", extra_body={"max_tokens": 99999}))
    assert sent[0]["max_tokens"] != 99999


def test_first_of_two_fenced_json_blocks_is_used() -> None:
    raw = 'Here:\n```json\n{"a": 1}\n```\nand also\n```json\n{"b": 2}\n```'
    assert extract_json_object(raw) == {"a": 1}


def test_provider_error_body_is_not_put_in_the_error_message() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "Incorrect API key provided: sk-abc***xyz"})

    with pytest.raises(LLMRequestError) as info:
        _run(handler, _cfg("openai"))
    assert "sk-" not in str(info.value)


def test_max_tokens_parameter_name_comes_from_config() -> None:
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "x"}}], "usage": {}})

    _run(handler, _cfg("openai", max_tokens_param="max_completion_tokens"))
    assert "max_tokens" not in sent[0] and sent[0]["max_completion_tokens"] > 0


def test_rate_limit_429_that_links_a_billing_page_is_still_a_rate_limit() -> None:
    body = json.dumps({"error": {
        "message": "Rate limit reached for model `qwen/qwen3.8-27b` on output tokens per minute (OTPM): Limit 1000, Used 967, "
                   "Requested 100. Please try again in 4.02s. Need more tokens? Upgrade to Dev Tier today at https://console.groq.com/settings/billing",
        "type": "tokens", "code": "rate_limit_exceeded"}})
    with pytest.raises(LLMRateLimited):
        _run(lambda _r: httpx.Response(429, text=body, headers={"content-type": "application/json"}), _cfg("openai"))

    quota = json.dumps({"error": {"message": "You exceeded your current quota", "type": "insufficient_quota", "code": "insufficient_quota"}})
    with pytest.raises(LLMRequestError) as info:
        _run(lambda _r: httpx.Response(429, text=quota, headers={"content-type": "application/json"}), _cfg("openai"))
    assert not isinstance(info.value, LLMRateLimited)


def test_trailing_comma_in_model_json_is_repaired() -> None:
    from compliance_planner.llm.client import extract_json_object

    raw = '{"plan": [{"step": "a", "citations": [{"source": "S1", "quote": "x, y"},]},], "open_questions": []}'
    assert extract_json_object(raw)["plan"][0]["citations"][0]["quote"] == "x, y"


def test_key_missing_its_closing_quote_is_repaired_but_quoted_text_is_untouched() -> None:
    from compliance_planner.llm.client import extract_json_object

    raw = '{"results": [{"id": 1, "settled": true}, {"id: 2, "settled": false}], "note": "Note: keep this"}'
    out = extract_json_object(raw)
    assert out["results"][1] == {"id": 2, "settled": False}
    assert out["note"] == "Note: keep this"
