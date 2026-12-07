import time

from langchain_core.messages import HumanMessage, SystemMessage

from app.json_utils import parse_llm_json
from app.llm import elapsed_ms, get_llm, stop_reason, usage_cost
from app.state import AgentResult, ResearchState

PLANNER_PROMPT = """You are an AI research planning specialist. Your job is to take a research topic and produce a structured search plan that will find relevant, citable academic papers.

## Rules
1. Break the topic into 4-8 specific search queries that will find papers on ArXiv, OpenAlex, and general academic sources.
2. Prioritize recent papers (last 2 years), but include older seminal/landmark papers if the topic requires them.
3. Each query should be specific enough to return < 50 results but broad enough to capture relevant work.
4. Cover different angles: methods, applications, benchmarks, surveys, theoretical foundations.
5. If the topic names specific authors or methods, include them in queries.
6. Return ONLY valid JSON with no markdown fences.

## Output format
{
  "queries": [
    "query string 1",
    "query string 2",
    ...
  ],
  "direction": "brief 2-3 sentence summary of the research direction",
  "key_concepts": ["concept1", "concept2", ...]
}
"""


def planner_node(state: ResearchState) -> dict:
    start = time.perf_counter()
    cost = 0.0
    error = ""
    status = "ok"
    reason = stop_reason(state)

    if reason:
        queries = [state.topic]
        notes = f"Planner skipped: {reason}"
        errors = state.errors
        status = "partial"
        error = reason
    else:
        try:
            msg = get_llm(0.1).invoke([
                SystemMessage(content=PLANNER_PROMPT),
                HumanMessage(content=f"Topic: {state.topic}"),
            ])
            cost = usage_cost(msg)
            plan = parse_llm_json(msg.content)
            queries = plan["queries"]
            if not isinstance(queries, list) or not queries:
                raise ValueError("planner returned an empty query list")
            notes = plan.get("direction", "")
            errors = state.errors
        except Exception as exc:
            # A failed plan should degrade to a broad topic search, not kill the run.
            queries = [state.topic]
            notes = f"Planner fallback: {type(exc).__name__}"
            errors = state.errors + [f"Planning failed: {type(exc).__name__}: {exc}"]
            status = "partial"
            error = f"{type(exc).__name__}: {exc}"

    return {
        "search_plan": queries,
        "notes": notes,
        "status": "searching",
        "errors": errors,
        "total_cost": state.total_cost + cost,
        "total_latency_ms": state.total_latency_ms + elapsed_ms(start),
        "agent_results": [
            AgentResult(
                agent="planner",
                status=status,
                summary=f"{len(queries)} queries",
                error=error,
                cost_usd=cost,
                latency_ms=elapsed_ms(start),
            )
        ],
        "agent_trace": [{
            "agent": "planner",
            "event": "planned" if status == "ok" else "fallback",
            "detail": f"{len(queries)} queries",
        }],
    }
