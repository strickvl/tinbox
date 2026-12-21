"""Anthropic SDK-based translation implementation.

Handles Anthropic (Claude) models through the anthropic Python SDK.
"""

from __future__ import annotations

import base64
from datetime import datetime
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from anthropic import AsyncAnthropic as AnthropicClient

from tinbox.core.translation._shared import (
    build_glossary_instruction,
    build_retry_decorator,
    build_system_instruction,
    get_model_name,
    parse_translation_response,
    prepare_request,
    request_cost,
    reraise_provider_error,
    usage_tokens,
    validate_image_content,
)
from tinbox.core.translation.interface import (
    ModelInterface,
    TranslationError,
    TranslationRequest,
    TranslationResponse,
    TranslationWithGlossaryResponse,
    TranslationWithoutGlossaryResponse,
)
from tinbox.core.types import ModelType
from tinbox.utils.logging import get_logger

try:
    from anthropic import (
        AsyncAnthropic,
        AuthenticationError,
        PermissionDeniedError,
        RateLimitError,
    )

    _ACCESS_ERRORS: tuple[type[Exception], ...] = (
        AuthenticationError,
        PermissionDeniedError,
    )
except ImportError:
    AsyncAnthropic = None
    RateLimitError = None
    _ACCESS_ERRORS = ()

logger = get_logger(__name__)

# Thinking budget mapping for reasoning_effort levels
_THINKING_BUDGETS: dict[str, int] = {
    "low": 1024,
    "medium": 4096,
    "high": 8192,
}

# Older Claude models that take a thinking budget. Every other Claude model gets
# adaptive thinking, so a new release works without a change here: models from
# Opus 4.7 on reject budgets with a 400.
_BUDGET_THINKING_MODELS = (
    "claude-3",
    "claude-haiku-4",
    "claude-sonnet-4",
    "claude-opus-4-5",
    "claude-opus-4-6",
)


def _check_anthropic_installed() -> type[AnthropicClient]:
    """Raise a clear error if the anthropic package is not installed."""
    if AsyncAnthropic is None:
        raise TranslationError(
            "Anthropic support is not installed. "
            "Install with: pip install tinbox[anthropic] or pip install tinbox[all]"
        )
    return AsyncAnthropic


completion_with_retry = build_retry_decorator(RateLimitError, logger)


def _uses_adaptive_thinking(model_name: str) -> bool:
    """Return whether a model takes adaptive thinking and an effort level."""
    return model_name.startswith("claude-") and not model_name.startswith(
        _BUDGET_THINKING_MODELS
    )


def _output_format(request: TranslationRequest) -> dict:
    """Build the JSON schema that the API holds the reply to."""
    # Imported here because the anthropic extra is optional
    from anthropic import transform_schema

    # create() with this schema returns truncated or invalid replies, unlike
    # parse(), which raises before their billed usage has been priced
    response_model = (
        TranslationWithGlossaryResponse
        if request.glossary
        else TranslationWithoutGlossaryResponse
    )
    return {"type": "json_schema", "schema": transform_schema(response_model)}


def _thinking_config(
    effort: Literal["minimal", "low", "medium", "high"],
) -> dict | None:
    """Map reasoning effort to Anthropic thinking configuration."""
    if effort == "minimal":
        return None
    budget = _THINKING_BUDGETS.get(effort)
    if budget is None:
        return None
    return {"type": "enabled", "budget_tokens": budget}


def _extract_text_from_response(content_blocks: list) -> str:
    """Extract text content from Anthropic response content blocks.

    Filters out thinking blocks and other non-text content, collecting
    only TextBlock text in order.
    """
    texts = []
    for block in content_blocks:
        if hasattr(block, "type") and block.type == "text":
            texts.append(block.text)

    if not texts:
        raise TranslationError("Invalid response format: no text content in response")

    return "".join(texts)


class AnthropicTranslator(ModelInterface):
    """Anthropic SDK-based translator for Claude models."""

    def __init__(self, max_tokens: int = 16384) -> None:
        self.max_tokens = max_tokens
        self._client: AnthropicClient | None = None

    def _get_client(self) -> AnthropicClient:
        """Get or create an AsyncAnthropic client."""
        client_class = _check_anthropic_installed()
        if self._client is None:
            self._client = client_class()
        return self._client

    def _build_content_blocks(
        self, request: TranslationRequest, clean_content: str | bytes
    ) -> list[dict]:
        """Build the user content blocks for the Anthropic messages API.

        Anthropic uses a single user message with multiple content blocks
        rather than multiple user messages.
        """
        blocks: list[dict] = []

        if request.context:
            blocks.append(
                {
                    "type": "text",
                    "text": f"[TRANSLATION_CONTEXT]{request.context}[/TRANSLATION_CONTEXT]",
                }
            )

        glossary_text = build_glossary_instruction(request)
        if glossary_text:
            blocks.append({"type": "text", "text": glossary_text})

        if request.content_type.startswith("text/"):
            if not isinstance(clean_content, str):
                raise TranslationError("Text content must be a string")
            blocks.append(
                {
                    "type": "text",
                    "text": (
                        f"[TRANSLATE_THIS]{clean_content}[/TRANSLATE_THIS]\n\n"
                        f"Translate the text between the [TRANSLATE_THIS]-tags to '{request.target_lang}' "
                        f"(preserve ALL markup/formatting and line-breaks). "
                        f"Respond ONLY with the JSON object as instructed."
                    ),
                }
            )
        else:
            if not isinstance(clean_content, bytes):
                raise TranslationError("Translation failed: Invalid image data")
            image_b64 = base64.b64encode(clean_content).decode()
            blocks.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": image_b64,
                    },
                }
            )
            blocks.append(
                {
                    "type": "text",
                    "text": (
                        f"Translate the contents of the image from {request.source_lang} "
                        f"to {request.target_lang}. Respond ONLY with the JSON object as instructed."
                    ),
                }
            )

        return blocks

    @completion_with_retry
    async def _make_completion_request(
        self, request: TranslationRequest, clean_content: str | bytes
    ):
        """Make a messages API request with retry on rate limits."""
        client = self._get_client()
        model_name = get_model_name(request)

        output_config: dict = {"format": _output_format(request)}
        kwargs: dict = {
            "model": model_name,
            "system": build_system_instruction(request),
            "messages": [
                {
                    "role": "user",
                    "content": self._build_content_blocks(request, clean_content),
                }
            ],
            "max_tokens": self.max_tokens,
            "output_config": output_config,
        }

        if _uses_adaptive_thinking(model_name):
            kwargs["thinking"] = {"type": "adaptive"}
            output_config["effort"] = (
                "low"
                if request.reasoning_effort == "minimal"
                else request.reasoning_effort
            )
        else:
            # API version 2026-10-21 (anthropic>=2) rejects `temperature`, so
            # every request samples at the default of 1.0.
            thinking = _thinking_config(request.reasoning_effort)
            if thinking:
                kwargs["thinking"] = thinking

        try:
            return await client.messages.create(**kwargs)
        except Exception as e:
            reraise_provider_error(e, RateLimitError, _ACCESS_ERRORS)

    async def translate(
        self,
        request: TranslationRequest,
    ) -> TranslationResponse:
        """Translate content using the Anthropic SDK."""
        start_time = datetime.now()

        try:
            prep = prepare_request(request)
            if prep is None:
                time_taken = (datetime.now() - start_time).total_seconds()
                return TranslationResponse(
                    text=request.content if isinstance(request.content, str) else "",
                    tokens_used=0,
                    cost=0.0,
                    time_taken=time_taken,
                )

            content_prefix, clean_content, content_suffix = prep

            if request.content_type.startswith("image/"):
                validate_image_content(clean_content)

            response = await self._make_completion_request(request, clean_content)

            # The provider bills a reply even when it is rejected below
            input_tokens, output_tokens = usage_tokens(
                response, "input_tokens", "output_tokens"
            )
            cost = request_cost(
                request, ModelType.ANTHROPIC, input_tokens, output_tokens
            )
            try:
                if not hasattr(response, "content") or not response.content:
                    raise TranslationError("No response from model")

                if (
                    hasattr(response, "stop_reason")
                    and response.stop_reason != "end_turn"
                ):
                    raise TranslationError(
                        f"Invalid stop reason from model: {response.stop_reason}, expected 'end_turn'"
                    )

                text, glossary_updates = parse_translation_response(
                    _extract_text_from_response(response.content),
                    glossary_enabled=bool(request.glossary),
                )
            except TranslationError as e:
                e.cost, e.input_tokens, e.output_tokens = (
                    cost,
                    input_tokens,
                    output_tokens,
                )
                raise

            tokens = input_tokens + output_tokens
            time_taken = (datetime.now() - start_time).total_seconds()
            final_text = content_prefix + text + content_suffix
            logger.debug("Final text: ", final_text=final_text)

            return TranslationResponse(
                text=final_text,
                tokens_used=tokens,
                cost=cost,
                time_taken=time_taken,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                glossary_updates=glossary_updates,
            )

        except TranslationError:
            raise
        except Exception as e:
            logger.error(f"Translation failed: {e!s}")
            raise TranslationError(f"Translation failed: {e!s}") from e
