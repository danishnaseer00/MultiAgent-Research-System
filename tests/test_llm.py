import pytest
from langchain_core.messages import AIMessage

from app.config import settings
from app.llm import stop_reason, usage_cost
from app.state import ResearchState


def test_usage_cost_uses_input_and_output_prices(monkeypatch):
    monkeypatch.setattr(settings, "llm_input_price_per_mtok", 1.0)
    monkeypatch.setattr(settings, "llm_output_price_per_mtok", 2.0)
    message = AIMessage(
        content="",
        usage_metadata={
            "input_tokens": 1_000_000,
            "output_tokens": 500_000,
            "total_tokens": 1_500_000,
        },
    )

    assert usage_cost(message) == pytest.approx(2.0)


def test_stop_reason_reports_budget():
    state = ResearchState(topic="test", max_budget=0.5, total_cost=0.5)
    assert stop_reason(state) == "budget"


def test_stop_reason_reports_timeout(monkeypatch):
    monkeypatch.setattr(settings, "max_run_seconds", 10)
    state = ResearchState(topic="test", created_at="2000-01-01T00:00:00+00:00")
    assert stop_reason(state) == "timeout"


def test_stop_reason_is_empty_when_budgets_remain():
    assert stop_reason(ResearchState(topic="test")) == ""


def test_zero_budgets_mean_unlimited(monkeypatch):
    monkeypatch.setattr(settings, "max_run_seconds", 0)
    state = ResearchState(
        topic="test",
        max_budget=0,
        total_cost=100.0,
        created_at="2000-01-01T00:00:00+00:00",
    )
    assert stop_reason(state) == ""
