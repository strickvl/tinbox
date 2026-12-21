"""Exercise Claude requests through the real SDK without network I/O."""

import json
import re
from typing import Literal

import httpx2
import pytest
from anthropic import AsyncAnthropic

from tinbox.core.translation.anthropic import AnthropicTranslator
from tinbox.core.translation.interface import (
    ProviderAccessError,
    TranslationError,
    TranslationRequest,
)
from tinbox.core.types import Glossary, ModelType


@pytest.mark.parametrize(
    ("model_name", "effort", "thinking", "output_effort", "temperature"),
    [
        ("claude-sonnet-5-5", "minimal", {"type": "adaptive"}, "low", None),
        ("claude-sonnet-5-5", "low", {"type": "adaptive"}, "low", None),
        ("claude-sonnet-5-5", "medium", {"type": "adaptive"}, "medium", None),
        ("claude-sonnet-5-5", "high", {"type": "adaptive"}, "high", None),
        ("claude-opus-5-5", "minimal", {"type": "adaptive"}, "low", None),
        ("claude-haiku-5-5", "minimal", {"type": "adaptive"}, "low", None),
        ("claude-fable-5-1", "high", {"type": "adaptive"}, "high", None),
        ("claude-opus-5-6", "minimal", {"type": "adaptive"}, "low", None),
        ("claude-opus-5-6", "high", {"type": "adaptive"}, "high", None),
        ("claude-sonnet-5-6", "high", {"type": "adaptive"}, "high", None),
        ("claude-fable-5-2", "high", {"type": "adaptive"}, "high", None),
        ("claude-opus-4-8", "high", {"type": "adaptive"}, "high", None),
        ("claude-sonnet-4-6", "minimal", None, None, None),
        (
            "claude-sonnet-4-6",
            "high",
            {"type": "enabled", "budget_tokens": 8192},
            None,
            None,
        ),
    ],
)
@pytest.mark.parametrize("max_tokens", [None, 12288])
@pytest.mark.asyncio
async def test_translation_through_real_sdk(
    model_name: str,
    effort: Literal["minimal", "low", "medium", "high"],
    thinking: dict | None,
    output_effort: str | None,
    temperature: float | None,
    max_tokens: int | None,
):
    requests: list[dict] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/v1/messages"
        body = json.loads(request.content)
        requests.append(body)
        if thinking is None:
            assert "thinking" not in body
        else:
            assert body["thinking"] == thinking
        assert body["output_config"].get("effort") == output_effort
        if temperature is None:
            assert "temperature" not in body
        else:
            assert body["temperature"] == temperature
        assert "top_p" not in body
        assert "top_k" not in body
        assert body["max_tokens"] == (16384 if max_tokens is None else max_tokens)
        assert body["model"] == model_name
        return httpx2.Response(
            200,
            json={
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": model_name,
                "content": [
                    {"type": "thinking", "thinking": "", "signature": "test"},
                    {"type": "text", "text": '{"translation": "Hello, world!"}'},
                ],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 12, "output_tokens": 8},
            },
        )

    async with AsyncAnthropic(
        api_key="test-key",
        base_url="http://test.invalid",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)),
    ) as client:
        translator = (
            AnthropicTranslator()
            if max_tokens is None
            else AnthropicTranslator(max_tokens=max_tokens)
        )
        translator._client = client
        response = await translator.translate(
            TranslationRequest(
                source_lang="de",
                target_lang="en",
                content="  Hallo, Welt!\n",
                content_type="text/plain",
                model=ModelType.ANTHROPIC,
                model_params={"model_name": model_name},
                reasoning_effort=effort,
            )
        )

    assert response.text == "  Hello, world!\n"
    assert response.tokens_used == 20
    assert len(requests) == 1


@pytest.mark.parametrize(
    ("glossary", "properties"),
    [
        (None, {"translation"}),
        (
            Glossary(entries={"Welt": "world"}),
            {"translation", "glossary_extension"},
        ),
    ],
)
@pytest.mark.asyncio
async def test_reply_schema_is_sent_to_the_api(
    glossary: Glossary | None, properties: set[str]
):
    formats: list[dict] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        formats.append(json.loads(request.content)["output_config"]["format"])
        return httpx2.Response(
            200,
            json={
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5-6",
                "content": [],
                "stop_reason": "schema_enforcement_failed",
                "stop_sequence": None,
                "usage": {"input_tokens": 1000, "output_tokens": 500},
            },
        )

    async with AsyncAnthropic(
        api_key="test-key",
        base_url="http://test.invalid",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)),
    ) as client:
        translator = AnthropicTranslator()
        translator._client = client
        with pytest.raises(TranslationError) as exc_info:
            await translator.translate(
                TranslationRequest(
                    source_lang="de",
                    target_lang="en",
                    content="Hallo, Welt!",
                    content_type="text/plain",
                    model=ModelType.ANTHROPIC,
                    model_params={"model_name": "claude-sonnet-5-6"},
                    glossary=glossary,
                )
            )

    assert exc_info.value.cost > 0
    assert [f["type"] for f in formats] == ["json_schema"]
    assert set(formats[0]["schema"]["properties"]) == properties
    assert formats[0]["schema"]["additionalProperties"] is False


@pytest.mark.parametrize(
    ("status", "error_type", "message"),
    [
        (401, "authentication_error", "invalid x-api-key"),
        (403, "permission_error", "invalid x-api-key"),
        (
            400,
            "invalid_request_error",
            "Your credit balance is too low to access the Anthropic API. "
            "Please go to Plans & Billing to upgrade or purchase credits.",
        ),
    ],
)
@pytest.mark.asyncio
async def test_access_errors_raise_provider_access_error(
    status: int, error_type: str, message: str
):
    requests: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(
            status,
            json={
                "type": "error",
                "error": {"type": error_type, "message": message},
            },
        )

    async with AsyncAnthropic(
        api_key="test-key",
        base_url="http://test.invalid",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(respond)),
    ) as client:
        translator = AnthropicTranslator()
        translator._client = client
        with pytest.raises(ProviderAccessError, match=re.escape(message)):
            await translator.translate(
                TranslationRequest(
                    source_lang="de",
                    target_lang="en",
                    content="Hallo, Welt!",
                    content_type="text/plain",
                    model=ModelType.ANTHROPIC,
                    model_params={"model_name": "claude-sonnet-5-5"},
                )
            )

    assert len(requests) == 1
