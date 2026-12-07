from app.agents.supervisor import (
    needs_claim_analysis,
    needs_source_repair,
    needs_writer_revision,
    route_from_supervisor,
    supervisor_node,
)
from app.state import AgentReview, ResearchState, ReviewIssue, Source


def _sources(count: int = 3) -> list[Source]:
    return [
        Source(title=f"Paper {i}", url=f"https://example.com/{i}", citation_key=f"key{i}")
        for i in range(count)
    ]


def _state(**updates) -> ResearchState:
    base = {
        "topic": "test",
        "sources": _sources(),
        "citation_review": AgentReview(score=100),
        "fact_review": AgentReview(score=90),
        "style_review": AgentReview(score=90),
        "review_score": 90,
        "revision_count": 1,
        "max_revisions": 3,
        "max_search_rounds": 1,
        "max_analyst_rounds": 1,
    }
    base.update(updates)
    return ResearchState(**base)


def _issue(problem: str = "unsupported claim", severity: str = "major") -> ReviewIssue:
    return ReviewIssue(
        severity=severity,
        location="Section 2",
        problem=problem,
        fix="Fix it.",
    )


def test_accepts_high_score():
    result = supervisor_node(_state(review_score=85))
    assert result["next_action"] == "end"
    assert result["status"] == "accepted"
    assert result["handoff"] is None


def test_accepts_exactly_80():
    result = supervisor_node(_state(review_score=80))
    assert result["next_action"] == "end"
    assert result["status"] == "accepted"


def test_stops_at_max_revisions():
    result = supervisor_node(_state(review_score=60, revision_count=3))
    assert result["next_action"] == "end"
    assert result["status"] == "max_revisions"


def test_routes_fabricated_citations_to_searcher():
    result = supervisor_node(_state(
        review_score=70,
        citation_review=AgentReview(
            score=60,
            issues=[_issue("Citation key is not in the provided source set (fabricated citation).")],
        ),
    ))

    assert result["next_action"] == "searcher"
    assert result["status"] == "searching"
    assert result["search_round"] == 1
    assert result["handoff"].to == "searcher"
    assert result["handoff"].reason == "source_gap"
    assert result["handoff"].done_when


def test_routes_thin_source_pool_to_searcher():
    result = supervisor_node(_state(
        review_score=70,
        sources=_sources(2),
    ))

    assert result["next_action"] == "searcher"
    assert result["search_round"] == 1
    assert "Only 2 sources" in result["handoff"].objective


def test_source_repair_is_capped():
    result = supervisor_node(_state(
        review_score=70,
        search_round=1,
        citation_review=AgentReview(
            score=60,
            issues=[_issue("fabricated citation")],
        ),
    ))

    assert result["next_action"] == "writer"


def test_routes_claim_problems_to_analyst():
    result = supervisor_node(_state(
        review_score=65,
        fact_review=AgentReview(
            score=60,
            feedback="Two claims are not supported by the cited sources.",
            issues=[_issue("Claim about adapter placement is unsupported.")],
        ),
    ))

    assert result["next_action"] == "analyst"
    assert result["status"] == "analyzing"
    assert result["analyst_round"] == 1
    assert result["handoff"].to == "analyst"
    assert result["handoff"].reason == "claim_gap"
    assert "unsupported" in result["handoff"].objective.lower()


def test_analyst_round_is_capped():
    result = supervisor_node(_state(
        review_score=65,
        analyst_round=1,
        fact_review=AgentReview(
            score=60,
            issues=[_issue("unsupported claim")],
        ),
    ))

    assert result["next_action"] == "writer"


def test_routes_prose_problems_to_writer():
    result = supervisor_node(_state(
        review_score=75,
        style_review=AgentReview(
            score=60,
            issues=[_issue("Missing related-work section.")],
        ),
    ))

    assert result["next_action"] == "writer"
    assert result["status"] == "revising"
    assert result["handoff"].to == "writer"
    assert result["handoff"].reason == "prose_gap"


def test_falls_back_to_writer_when_revisions_remain():
    result = supervisor_node(_state(review_score=75))
    assert result["next_action"] == "writer"


def test_ends_without_a_route_when_budget_exhausted():
    result = supervisor_node(_state(review_score=75, revision_count=3))
    assert result["next_action"] == "end"
    assert result["status"] == "max_revisions"


def test_stops_when_cost_budget_is_exhausted():
    result = supervisor_node(_state(
        review_score=75,
        total_cost=1.0,
        max_budget=0.5,
    ))

    assert result["next_action"] == "end"
    assert result["status"] == "budget_exhausted"
    assert result["stop_reason"] == "budget"


def test_stops_when_latency_budget_is_exhausted(monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "max_run_seconds", 1)
    result = supervisor_node(_state(
        review_score=75,
        created_at="2000-01-01T00:00:00+00:00",
    ))

    assert result["next_action"] == "end"
    assert result["status"] == "timeout"
    assert result["stop_reason"] == "timeout"


def test_route_mapping():
    assert route_from_supervisor(_state(next_action="searcher")) == "searcher"
    assert route_from_supervisor(_state(next_action="end")) == "end"
    assert route_from_supervisor(_state()) == "end"


def test_source_repair_ignores_failed_citation_review():
    state = _state(
        review_score=70,
        citation_review=AgentReview(error="checker crashed"),
    )
    assert needs_source_repair(state) is False


def test_claim_analysis_ignores_failed_fact_review():
    state = _state(
        fact_review=AgentReview(score=10, error="checker crashed"),
    )
    assert needs_claim_analysis(state) is False


def test_writer_revision_ignores_failed_style_review():
    state = _state(
        style_review=AgentReview(score=10, error="checker crashed"),
    )
    assert needs_writer_revision(state) is False


def test_source_repair_detects_thin_pool():
    assert needs_source_repair(_state(review_score=70, sources=_sources(2)))
    assert not needs_source_repair(_state(review_score=70))
