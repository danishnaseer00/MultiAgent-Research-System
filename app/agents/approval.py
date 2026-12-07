from langgraph.types import interrupt

from app.config import settings
from app.state import AgentResult, ResearchState


def approval_gate(state: ResearchState) -> dict:
    """Pause after planning when human approval is enabled.

    Disabled by default, so the API/UI contract is unchanged. When enabled,
    the graph interrupts and waits for POST /research/approve/{thread_id}.
    """
    if not settings.human_approval:
        return {"human_approved": True}

    decision = interrupt({
        "topic": state.topic,
        "queries": state.search_plan,
        "direction": state.notes[:1500],
        "message": "Approve the search plan to continue.",
    })

    if not isinstance(decision, dict):
        decision = {"approved": bool(decision)}

    approved = bool(decision.get("approved", False))
    feedback = str(decision.get("feedback", "") or "")
    queries = decision.get("queries") or []
    if not isinstance(queries, list):
        queries = []

    return {
        "human_approved": approved,
        "human_feedback": feedback,
        "search_plan": [str(q) for q in queries if str(q).strip()] or state.search_plan,
        "status": "searching" if approved else "rejected",
        "agent_results": [
            AgentResult(
                agent="approval_gate",
                status="ok",
                summary="approved" if approved else "rejected by human",
            )
        ],
        "agent_trace": [{
            "agent": "approval_gate",
            "event": "decision",
            "detail": "approved" if approved else "rejected",
        }],
    }


def route_after_approval(state: ResearchState) -> str:
    return "search" if state.human_approved else "end"
