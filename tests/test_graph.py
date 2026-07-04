from app.graph import build_graph, review_router
from app.state import ResearchState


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
