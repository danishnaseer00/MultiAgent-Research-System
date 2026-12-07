"""Single DeepSeek client plus run-budget helpers.

Every agent goes through ``get_llm`` so provider, timeout, retries, and pricing
live in one place.
"""

import time
from datetime import UTC, datetime
from typing import Any

from langchain_openai import ChatOpenAI

from app.config import settings
from app.state import ResearchState


def get_llm(temperature: float = 0.1, tools: list[Any] | None = None):
    llm = ChatOpenAI(
        model=settings.deepseek_model,
        api_key=settings.deepseek_api_key,
        base_url=settings.deepseek_base_url,
        temperature=temperature,
        timeout=settings.llm_timeout_seconds,
        max_retries=2,
    )
    return llm.bind_tools(tools) if tools else llm


def usage_cost(message: Any) -> float:
    """Estimate USD cost from LangChain's usage metadata."""
    usage = getattr(message, "usage_metadata", None) or {}
    input_tokens = int(usage.get("input_tokens") or 0)
    output_tokens = int(usage.get("output_tokens") or 0)
    return (
        input_tokens * settings.llm_input_price_per_mtok
        + output_tokens * settings.llm_output_price_per_mtok
    ) / 1_000_000


def elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000


def elapsed_seconds(state: ResearchState) -> float:
    try:
        started = datetime.fromisoformat(state.created_at)
    except (TypeError, ValueError):
        return 0.0
    if started.tzinfo is None:
        started = started.replace(tzinfo=UTC)
    return max(0.0, (datetime.now(UTC) - started).total_seconds())


def stop_reason(state: ResearchState) -> str:
    """Return ``budget`` or ``timeout`` when the run should stop spending."""
    if 0 < state.max_budget <= state.total_cost:
        return "budget"
    if settings.max_run_seconds > 0 and elapsed_seconds(state) >= settings.max_run_seconds:
        return "timeout"
    return ""


def stopped_status(reason: str) -> str:
    return "budget_exhausted" if reason == "budget" else "timeout"
