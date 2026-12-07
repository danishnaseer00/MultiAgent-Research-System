from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.config import settings
from app.graph import after_search, build_graph
from app.state import ResearchState, Source


def test_graph_compiles():
    builder = build_graph()
    graph = builder.compile()
    assert graph is not None


def test_graph_has_correct_nodes():
    builder = build_graph()
    expected = {
        "planner",
        "approval_gate",
        "searcher",
        "analyst",
        "writer",
        "reviewer",
        "supervisor",
    }
    assert set(builder.nodes) == expected


def test_after_search_continues_with_sources():
    state = ResearchState(
        topic="test",
        sources=[Source(title="A paper", url="https://example.com", citation_key="a2024")],
    )
    assert after_search(state) == "continue"


def test_after_search_ends_without_sources():
    assert after_search(ResearchState(topic="test")) == "empty"


def test_after_search_stops_when_budget_is_exhausted():
    state = ResearchState(
        topic="test",
        sources=[Source(title="A paper", url="https://example.com", citation_key="a2024")],
        max_budget=0.1,
        total_cost=0.2,
    )
    assert after_search(state) == "stop"


def test_graph_stops_cleanly_when_budget_is_exhausted(research_state):
    state = research_state.model_copy(update={
        "max_budget": 0.01,
        "total_cost": 1.0,
    })
    result = build_graph().compile().invoke(state)

    assert result["status"] == "budget_exhausted"
    assert result["stop_reason"] == "budget"
    assert not result["latex_content"]


def test_graph_revises_and_keeps_trace_unique(monkeypatch, research_state):
    from app.agents import reviewer as reviewer_module
    from app.state import AgentReview

    calls = {"fact": 0, "style": 0}

    def fake_llm_review(prompt, content):
        kind = "fact" if "fact-check" in prompt.lower() else "style"
        calls[kind] += 1
        score = 50 if calls[kind] == 1 else 90
        return AgentReview(score=score, feedback=f"{kind} pass {calls[kind]}")

    monkeypatch.setattr(reviewer_module, "_run_llm_review", fake_llm_review)

    graph = build_graph().compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "test-revision-thread"}}
    result = graph.invoke(research_state, config)

    # The first review has only two curated sources and a low score, so the
    # supervisor triggers one source-repair round before the writer revises.
    assert result["search_round"] == 1
    assert result["revision_count"] == 2
    assert result["review_score"] >= 80
    assert result["status"] == "accepted"

    supervisor_routes = [
        event["detail"] for event in result["agent_trace"]
        if event["agent"] == "supervisor"
    ]
    assert any("searcher" in route for route in supervisor_routes)
    assert any("end" in route for route in supervisor_routes)

    writer_events = [e for e in result["agent_trace"] if e["agent"] == "writer"]
    review_events = [
        e for e in result["agent_trace"]
        if e["agent"] in {"citation_checker", "fact_checker", "style_checker", "review_aggregator"}
    ]
    # Two writer passes (draft + skipped compile each) and two review passes.
    assert len(writer_events) == 4
    assert len(review_events) == 8

    search_results = [
        r for r in result["agent_results"] if r.agent == "search_agent"
    ]
    assert len(search_results) == 2
    assert all(r.status in {"ok", "partial"} for r in search_results)


def test_graph_checkpoints_state(research_state):
    graph = build_graph().compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "test-checkpoint-thread"}}

    result = graph.invoke(research_state, config)
    snapshot = graph.get_state(config)

    assert snapshot.values["topic"] == research_state.topic
    assert snapshot.values["review_score"] == result["review_score"]
    assert snapshot.values["status"] == "accepted"
    assert len(snapshot.values["sources"]) >= 2


def test_graph_interrupts_for_human_approval(monkeypatch, research_state):
    monkeypatch.setattr(settings, "human_approval", True)

    graph = build_graph().compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "test-approval-thread"}}

    first = graph.invoke(research_state, config)
    assert "__interrupt__" in first
    assert "search_plan" in first

    snapshot = graph.get_state(config)
    assert snapshot.next == ("approval_gate",)

    final = graph.invoke(
        Command(resume={"approved": True, "feedback": "looks good"}),
        config,
    )

    assert final["human_approved"] is True
    assert final["human_feedback"] == "looks good"
    assert final["status"] == "accepted"
    assert len(final["sources"]) >= 2
    assert final["latex_content"]


def test_graph_rejection_stops_after_approval(monkeypatch, research_state):
    monkeypatch.setattr(settings, "human_approval", True)

    graph = build_graph().compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "test-rejection-thread"}}

    graph.invoke(research_state, config)
    final = graph.invoke(Command(resume={"approved": False}), config)

    assert final["human_approved"] is False
    assert final["status"] == "rejected"
    assert final["sources"] == []
    assert not any(event["agent"] == "writer" for event in final["agent_trace"])
