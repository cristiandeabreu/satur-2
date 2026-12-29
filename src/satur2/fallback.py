"""
Fallback routing logic for SATUR2 models.
Provides automatic fallback on quota/rate limit errors across configured models.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional

logger = logging.getLogger(__name__)


class ModelRole(Enum):
    """Model roles for routing."""
    CHAT_GERAL = "chat_geral"
    LONG_CONTEXT = "long_context"
    REASONING = "reasoning"
    VISION = "vision"
    FALLBACK = "fallback"


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for a model in the fallback chain."""
    id: str
    role: ModelRole
    provider: str
    max_tokens: int = 1024
    temperature: float = 0.7
    supports_streaming: bool = True
    supports_tools: bool = False


# Fallback chain ordered by role priority
MODEL_CHAIN = [
    # Chat geral - rápido, barato, bom para conversa
    ModelConfig(
        id="deepseek-flash",
        role=ModelRole.CHAT_GERAL,
        provider="deepseek",
        max_tokens=1024,
        temperature=0.7,
    ),
    # Long context - docs, pesquisa, arquivos grandes
    ModelConfig(
        id="gemini-3.7-flash",
        role=ModelRole.LONG_CONTEXT,
        provider="google",
        max_tokens=1024,
        temperature=0.7,
    ),
    # Reasoning pesado - coding complexo, lógica
    ModelConfig(
        id="nvidia/nemotron-3-ultra-550b-a55b",
        role=ModelRole.REASONING,
        provider="nvidia",
        max_tokens=2048,
        temperature=0.6,
    ),
    # Vision + texto
    ModelConfig(
        id="nvidia/nemotron-3.5-super-vl-120b-a12b",
        role=ModelRole.VISION,
        provider="nvidia",
        max_tokens=1024,
        temperature=0.7,
    ),
    # Fallback final - Workers AI (Cloudflare)
    ModelConfig(
        id="@cf/meta/llama-3.1-8b-instruct",
        role=ModelRole.FALLBACK,
        provider="cloudflare",
        max_tokens=1024,
        temperature=0.7,
    ),
]


# Quota/rate limit error patterns to trigger fallback
QUOTA_ERROR_PATTERNS = [
    "quota",
    "rate limit",
    "rate_limit",
    "too many requests",
    "insufficient quota",
    "billing",
    "credit",
    "429",
    "503",
    "capacity",
    "overloaded",
]


def is_quota_error(error: Exception) -> bool:
    """Check if error indicates quota/rate limit exhaustion."""
    error_str = str(error).lower()
    return any(pattern in error_str for pattern in QUOTA_ERROR_PATTERNS)


def is_http_quota_error(status_code: int) -> bool:
    """Check if HTTP status code indicates quota/rate limit."""
    return status_code in (429, 503, 509)


@dataclass
class CallResult:
    """Result of a model call."""
    success: bool
    content: str
    model_id: str
    latency_ms: int
    error: str | None = None
    fallback_used: bool = False


class ModelCaller:
    """Abstract model caller - implement for your integration."""

    async def call(
        self,
        model_id: str,
        messages: list[dict],
        *,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        stream: bool = False,
        **kwargs,
    ) -> tuple[str, int]:
        """
        Call a model and return (content, latency_ms).
        Raise exception on failure.
        """
        raise NotImplementedError("Implement in your integration")


async def call_with_fallback(
    caller: "ModelCaller",
    messages: list[dict],
    *,
    role: "ModelRole" = ModelRole.CHAT_GERAL,
    temperature: float = 0.7,
    max_tokens: int = 1024,
    stream: bool = False,
    **kwargs,
) -> "CallResult":
    """
    Call models in fallback chain until one succeeds.
    """
    if role != ModelRole.CHAT_GERAL:
        chain = [m for m in MODEL_CHAIN if m.role == role or m.role == ModelRole.FALLBACK]
    else:
        chain = MODEL_CHAIN

    last_error: Exception | None = None

    for model in MODEL_CHAIN:
        try:
            logger.info(f"Trying model: {model.id} (role: {model.role.value})")
            start = time.perf_counter()

            content = await caller.call(
                model_id=model.id,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=stream,
            )

            latency_ms = int((time.perf_counter() - start) * 1000)
            logger.info(f"Model {model.id} succeeded in {latency_ms}ms")

            return CallResult(
                success=True,
                content=content,
                model_id=model.id,
                latency_ms=latency_ms,
                fallback_used=model.role == ModelRole.FALLBACK,
            )

        except Exception as e:
            last_error = e
            error_msg = str(e)
            logger.warning(f"Model {model.id} failed: {error_msg}")

            if is_quota_error(e) or is_http_quota_error(getattr(e, 'status_code', 0)):
                logger.info(f"Quota/rate limit hit on {model.id}, trying fallback...")
                continue
            else:
                logger.error(f"Non-quota error on {model.id}, aborting chain")
                raise

    error_msg = f"All models in fallback chain exhausted. Last error: {last_error}"
    logger.error(error_msg)
    raise RuntimeError(error_msg) from last_error


def select_model_for_task(task_type: str):
    """Select best model for a task type."""
    task_map = {
        "chat": ModelRole.CHAT_GERAL,
        "research": ModelRole.LONG_CONTEXT,
        "coding": ModelRole.REASONING,
        "analysis": ModelRole.REASONING,
        "vision": ModelRole.VISION,
        "image": ModelRole.VISION,
    }
    role = task_map.get(task_type.lower(), ModelRole.CHAT_GERAL)
    return next(m for m in MODEL_CHAIN if m.role == role)


class SATUR2ModelCaller:
    """SATUR2-specific model caller template."""

    def __init__(self, cli_binary: str = "satur2"):
        self.cli_binary = cli_binary

    async def call(
        self,
        model_id: str,
        messages: list[dict],
        *,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        stream: bool = False,
        **kwargs,
    ) -> str:
        """
        Call model via SATUR2 CLI. Implement based on your integration.
        """
        import subprocess
        import json

        cmd = [
            self.cli_binary,
            "chat",
            "--model", model_id,
            "--temperature", str(temperature),
            "--max-tokens", str(max_tokens),
        ]

        if stream:
            cmd.append("--stream")

        input_data = json.dumps({"messages": messages})

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        stdout, stderr = await proc.communicate(input=input_data.encode())

        if proc.returncode != 0:
            raise RuntimeError(f"SATUR2 call failed: {stderr.decode()}")

        result = json.loads(stdout.decode())
        return result.get("content", "")


async def satur2_call(
    messages: list[dict],
    *,
    task_type: str = "chat",
    temperature: float = 0.7,
    max_tokens: int = 1024,
    **kwargs,
) -> "CallResult":
    """
    High-level SATUR2 call with automatic model selection and fallback.
    """
    from satur2.fallback import ModelRole, select_model_for_task
    role = select_model_for_task(task_type).role

    from satur2.fallback import call_with_fallback, SATUR2ModelCaller
    return await call_with_fallback(
        caller=SATUR2ModelCaller(),
        messages=messages,
        role=role,
        temperature=temperature,
        max_tokens=max_tokens,
    )


__all__ = [
    "ModelRole",
    "ModelConfig",
    "MODEL_CHAIN",
    "CallResult",
    "ModelCaller",
    "SATUR2ModelCaller",
    "call_with_fallback",
    "satur2_call",
    "select_model_for_task",
    "is_quota_error",
    "is_http_quota_error",
]
