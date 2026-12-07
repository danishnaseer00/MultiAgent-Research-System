import operator
from datetime import UTC, datetime
from typing import Annotated, Any, Literal

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


class Source(BaseModel):
    title: str
    authors: list[str] = []
    url: str = ""
    source_type: str = "web"
    published_date: str = ""
    content_snippet: str = ""
    citation_key: str = ""


class ReviewIssue(BaseModel):
    severity: str = "minor"
    location: str = ""
    problem: str = ""
    fix: str = ""


class AgentReview(BaseModel):
    score: int = 0
    feedback: str = ""
    issues: list[ReviewIssue] = Field(default_factory=list)
    error: str = ""
    cost_usd: float = 0.0


class Handoff(BaseModel):
    """Typed instruction passed from the supervisor to the next worker."""

    to: Literal["searcher", "analyst", "writer", "human", "end"] = "writer"
    objective: str = ""
    reason: str = ""
    done_when: str = ""


class AgentResult(BaseModel):
    """Structured outcome every worker appends to the blackboard."""

    agent: str
    status: Literal["ok", "partial", "failed"] = "ok"
    summary: str = ""
    error: str = ""
    cost_usd: float = 0.0
    latency_ms: float = 0.0


class ClaimFinding(BaseModel):
    claim: str = ""
    location: str = ""
    status: Literal["supported", "unsupported", "overstated"] = "unsupported"
    support: str = ""
    fix: str = ""


class ResearchState(BaseModel):
    topic: str
    search_plan: list[str] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)
    notes: str = ""
    latex_content: str = ""
    review_feedback: str = ""
    review_score: int = 0
    revision_count: int = 0
    max_revisions: int = 3
    status: str = "planning"
    errors: list[str] = Field(default_factory=list)
    total_cost: float = 0.0
    total_latency_ms: float = 0.0
    stop_reason: str = ""
    max_budget: float = 0.50
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())

    # --- Search agent scratchpad -------------------------------------------
    # This is the ReAct transcript for the search worker. Only AI and tool
    # messages are stored here; the system prompt is rebuilt on each turn.
    search_messages: Annotated[list[AnyMessage], add_messages] = Field(default_factory=list)
    search_iterations: int = 0
    raw_sources: list[Source] = Field(default_factory=list)

    # --- Writer agent state ------------------------------------------------
    compile_attempts: int = 0
    compile_ok: bool = False
    compile_log: str = ""

    # --- Review team state -------------------------------------------------
    citation_review: AgentReview = Field(default_factory=AgentReview)
    fact_review: AgentReview = Field(default_factory=AgentReview)
    style_review: AgentReview = Field(default_factory=AgentReview)
    review_issues: list[ReviewIssue] = Field(default_factory=list)
    review_dimensions: dict[str, int] = Field(default_factory=dict)

    # --- Supervisor / dynamic routing --------------------------------------
    next_action: str = ""
    handoff: Handoff | None = None
    search_round: int = 0
    max_search_rounds: int = 1
    analyst_round: int = 0
    max_analyst_rounds: int = 1
    analyst_notes: str = ""
    claims: list[ClaimFinding] = Field(default_factory=list)

    # --- Human-in-the-loop -------------------------------------------------
    human_approved: bool | None = None
    human_feedback: str = ""

    # --- Structured worker outcomes ----------------------------------------
    # operator.add lets parallel review branches append without clobbering
    # one another, and keeps a full audit trail across revisions.
    agent_results: Annotated[list[AgentResult], operator.add] = Field(default_factory=list)

    # --- Observability -----------------------------------------------------
    # operator.add lets parallel review branches append without clobbering
    # each other's traces.
    agent_trace: Annotated[list[dict[str, Any]], operator.add] = Field(default_factory=list)
