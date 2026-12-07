from langgraph.graph import END, START, StateGraph

from app.agents.analyst import analyst_node
from app.agents.approval import approval_gate, route_after_approval
from app.agents.planner import planner_node
from app.agents.reviewer import reviewer_node
from app.agents.searcher import searcher_node
from app.agents.supervisor import route_from_supervisor, supervisor_node
from app.agents.writer import writer_node
from app.llm import stop_reason
from app.state import ResearchState


def after_search(state: ResearchState) -> str:
    """Do not hand an empty source set to the writer."""
    if stop_reason(state):
        return "stop"
    return "continue" if state.sources else "empty"


def build_graph() -> StateGraph:
    builder = StateGraph(ResearchState)

    builder.add_node("planner", planner_node)
    builder.add_node("approval_gate", approval_gate)
    builder.add_node("searcher", searcher_node)
    builder.add_node("analyst", analyst_node)
    builder.add_node("writer", writer_node)
    builder.add_node("reviewer", reviewer_node)
    builder.add_node("supervisor", supervisor_node)

    builder.add_edge(START, "planner")
    builder.add_edge("planner", "approval_gate")
    builder.add_conditional_edges(
        "approval_gate",
        route_after_approval,
        {"search": "searcher", "end": END},
    )

    builder.add_conditional_edges(
        "searcher",
        after_search,
        {"continue": "writer", "empty": END, "stop": END},
    )

    builder.add_edge("analyst", "writer")
    builder.add_edge("writer", "reviewer")
    builder.add_edge("reviewer", "supervisor")

    builder.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {
            "searcher": "searcher",
            "analyst": "analyst",
            "writer": "writer",
            "end": END,
        },
    )

    return builder
