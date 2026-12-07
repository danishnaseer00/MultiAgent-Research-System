from app.config import settings
from app.main import ResearchRequest, _initial_state


def test_initial_state_clamps_budget_and_revisions(monkeypatch):
    monkeypatch.setattr(settings, "max_budget_per_run", 0.5)
    monkeypatch.setattr(settings, "max_revisions", 3)

    state = _initial_state(ResearchRequest(
        topic="test",
        max_budget=10.0,
        max_revisions=99,
    ))

    assert state.max_budget == 0.5
    assert state.max_revisions == 3


def test_initial_state_allows_lower_budget(monkeypatch):
    monkeypatch.setattr(settings, "max_budget_per_run", 0.5)

    state = _initial_state(ResearchRequest(topic="test", max_budget=0.1))

    assert state.max_budget == 0.1


def test_initial_state_replaces_non_positive_budget(monkeypatch):
    monkeypatch.setattr(settings, "max_budget_per_run", 0.5)

    state = _initial_state(ResearchRequest(topic="test", max_budget=0))

    assert state.max_budget == 0.5
