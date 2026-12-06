from langgraph.checkpoint.memory import InMemorySaver

from app.graph import after_search, build_graph, review_router
from app.state import ResearchState, Source


def test_graph_compiles():
    builder = build_graph()
    graph = builder.compile()
    assert graph is not None


def test_review_router_accepts_high_score():
    state = ResearchState(topic="test", review_score=85)
    assert review_router(state) == "accept"


def test_review_router_revises_low_score():
    state = ResearchState(topic="test", review_score=50, revision_count=0, max_revisions=3)
    assert review_router(state) == "revise"


def test_review_router_accepts_after_max_revisions():
    state = ResearchState(topic="test", review_score=50, revision_count=3, max_revisions=3)
    assert review_router(state) == "accept"


def test_review_router_accepts_score_80():
    state = ResearchState(topic="test", review_score=80)
    assert review_router(state) == "accept"


def test_graph_has_correct_nodes():
    builder = build_graph()
    expected = {"planner", "searcher", "writer", "reviewer"}
    assert set(builder.nodes) == expected


def test_after_search_continues_with_sources():
    state = ResearchState(
        topic="test",
        sources=[Source(title="A paper", url="https://example.com", citation_key="a2024")],
    )
    assert after_search(state) == "continue"


def test_after_search_ends_without_sources():
    assert after_search(ResearchState(topic="test")) == "empty"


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

    assert result["revision_count"] == 2
    assert result["review_score"] >= 80
    assert result["status"] == "accepted"

    writer_events = [e for e in result["agent_trace"] if e["agent"] == "writer"]
    review_events = [
        e for e in result["agent_trace"]
        if e["agent"] in {"citation_checker", "fact_checker", "style_checker", "review_aggregator"}
    ]
    # Two writer passes (draft + skipped compile each) and two review passes.
    assert len(writer_events) == 4
    assert len(review_events) == 8


def test_graph_checkpoints_state(research_state):
    graph = build_graph().compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "test-checkpoint-thread"}}

    result = graph.invoke(research_state, config)
    snapshot = graph.get_state(config)

    assert snapshot.values["topic"] == research_state.topic
    assert snapshot.values["review_score"] == result["review_score"]
    assert snapshot.values["status"] in {"accepted", "revising"}
    assert len(snapshot.values["sources"]) >= 2
