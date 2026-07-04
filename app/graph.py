from langgraph.graph import StateGraph, START, END
from app.state import ResearchState
from app.agents.planner import planner_node
from app.agents.searcher import searcher_node
from app.agents.writer import writer_node
from app.agents.reviewer import reviewer_node


def review_router(state: ResearchState) -> str:
    if state.review_score >= 80 or state.revision_count >= state.max_revisions:
        return "accept"
    return "revise"


def build_graph() -> StateGraph:
    builder = StateGraph(ResearchState)

    builder.add_node("planner", planner_node)
    builder.add_node("searcher", searcher_node)
    builder.add_node("writer", writer_node)
    builder.add_node("reviewer", reviewer_node)

    builder.add_edge(START, "planner")
    builder.add_edge("planner", "searcher")
    builder.add_edge("searcher", "writer")
    builder.add_edge("writer", "reviewer")

    builder.add_conditional_edges(
        "reviewer",
        review_router,
        {"accept": END, "revise": "writer"},
    )

    return builder
