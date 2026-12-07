import json
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph

from app.config import settings
from app.json_utils import parse_llm_json
from app.llm import elapsed_ms, get_llm, stop_reason, stopped_status, usage_cost
from app.state import AgentResult, ResearchState, Source
from app.tools.arxiv_tool import search_arxiv
from app.tools.exa_tool import search_exa
from app.tools.openalex_tool import search_openalex


def _source_key(source: Source) -> str:
    return source.title.lower().strip().rstrip(".") or source.url.lower().strip()


def _deduplicate(sources: list[Source]) -> list[Source]:
    seen: set[str] = set()
    unique: list[Source] = []
    for source in sources:
        key = _source_key(source)
        if key and key not in seen:
            seen.add(key)
            unique.append(source)
    return unique


# ---------------------------------------------------------------------------
# Tools available to the search agent
# ---------------------------------------------------------------------------

@tool
def arxiv_search(query: str, max_results: int = 5) -> str:
    """Search ArXiv for academic papers. Best for CS, ML, physics, and math."""
    sources = search_arxiv(query, max_results=max_results)
    return json.dumps([s.model_dump() for s in sources])


@tool
def openalex_search(query: str, max_results: int = 5) -> str:
    """Search OpenAlex for scholarly works across all disciplines."""
    sources = search_openalex(query, max_results=max_results)
    return json.dumps([s.model_dump() for s in sources])


@tool
def exa_search(query: str, max_results: int = 5) -> str:
    """Search the open web with Exa. Use for recent or non-arXiv sources."""
    sources = search_exa(query, max_results=max_results)
    return json.dumps([s.model_dump() for s in sources])


SEARCH_TOOLS = [arxiv_search, openalex_search, exa_search]
_TOOL_REGISTRY = {t.name: t for t in SEARCH_TOOLS}


# ---------------------------------------------------------------------------
# Search agent prompt
# ---------------------------------------------------------------------------

SEARCH_AGENT_PROMPT = """You are the search agent in a multi-agent research system.

Your job is to gather high-quality, citable sources for the research topic. You
have three tools:
- arxiv_search(query, max_results)
- openalex_search(query, max_results)
- exa_search(query, max_results)  (may return nothing if no API key is set)

## How to work
1. The first planned queries were already fetched in parallel and are listed as
   "Already collected". Assess that coverage before searching again.
2. After each batch of results, assess coverage: methods, applications, surveys,
   benchmarks, and recent work.
3. If coverage is weak, call more tools with refined or different queries.
4. Prefer ArXiv and OpenAlex. Use Exa only for recent or non-arXiv material.
5. Never fabricate sources. Only report what the tools return.
6. Stop calling tools when you have enough strong sources. Then reply with a
   short summary of coverage and no tool calls.
7. If a supervisor repair objective is present, target the missing or
   fabricated sources it names. Do not repeat queries that already succeeded.

You are not the writer. Do not produce a paper. Do not invent citation keys.
"""

CURATOR_PROMPT = """You are a research source curator. Given a research topic and raw results from ArXiv, OpenAlex, and Exa, your job is to:

1. Remove duplicates (same paper from different sources — keep the one with more metadata).
2. Rank results by relevance to the topic.
3. Assign a unique citation_key for each source (e.g., "smith2024transformer").
4. Ensure every source has at least: title, authors, url, published_date.
5. Return ONLY valid JSON.

## Output format
{
  "sources": [
    {
      "title": "Exact paper title",
      "authors": ["Author1", "Author2"],
      "url": "https://...",
      "source_type": "arxiv",
      "published_date": "2024-03-15",
      "content_snippet": "First 500 chars of abstract...",
      "citation_key": "author2024keyword"
    }
  ],
  "notes": "Brief synthesis of what these sources collectively cover and what's missing."
}
"""


def _search_intensity(budget: float) -> tuple[int, int, bool]:
    """Map the user's budget to retrieval breadth."""
    if budget < 0.25:
        return 2, 3, False
    if budget < 0.50:
        return 5, 5, False
    if budget < 1.00:
        return 8, 8, True
    return 15, 12, True


def _search_context(state: ResearchState) -> str:
    per_query, query_limit, include_exa = _search_intensity(state.max_budget)
    queries = "\n".join(f"- {q}" for q in state.search_plan[:query_limit])
    parts = [
        (
            f"Topic: {state.topic}\n\n"
            f"Planned queries:\n{queries or '- (none)'}\n\n"
            f"Search intensity: use max_results={per_query} per tool call.\n"
            f"Exa available: {'yes' if include_exa else 'prefer ArXiv/OpenAlex only'}.\n"
            f"Already collected: {len(state.raw_sources)} raw sources.\n"
            f"Search round: {state.search_round + 1}."
        ),
    ]

    if state.handoff and state.handoff.objective:
        parts.append(
            "Supervisor repair objective:\n"
            f"{state.handoff.objective}\n"
            f"Done when: {state.handoff.done_when}"
        )
    if state.human_feedback:
        parts.append(f"Human feedback on the plan:\n{state.human_feedback}")
    if state.review_feedback:
        parts.append(f"Review feedback:\n{state.review_feedback[:1500]}")

    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Parallel fan-out and ReAct nodes
# ---------------------------------------------------------------------------

def fan_out(state: ResearchState) -> dict:
    """Fetch the first planned queries from all providers concurrently.

    The LLM still owns later refinement. This just removes the serial
    query-by-query warm-up from the critical path.
    """
    if state.search_round > 0 or not state.search_plan or stop_reason(state):
        return {}

    per_query, query_limit, include_exa = _search_intensity(state.max_budget)
    limit = min(query_limit, settings.search_fanout_queries)
    queries = state.search_plan[:limit]
    providers = [search_arxiv, search_openalex]
    if include_exa and settings.exa_api_key:
        providers.append(search_exa)

    jobs = [(provider, query) for query in queries for provider in providers]
    if not jobs:
        return {}

    max_results = min(per_query, 3)

    def run(job: tuple[Any, str]) -> tuple[list[Source], str]:
        provider, query = job
        try:
            return provider(query, max_results=max_results), ""
        except Exception as exc:
            return [], f"{provider.__name__} failed: {type(exc).__name__}: {exc}"

    with ThreadPoolExecutor(
        max_workers=min(settings.max_search_workers, len(jobs))
    ) as pool:
        results = list(pool.map(run, jobs))

    found = [source for batch, _ in results for source in batch]
    errors = [error for _, error in results if error]

    return {
        "raw_sources": _deduplicate(state.raw_sources + found),
        "errors": state.errors + errors,
        "agent_trace": [{
            "agent": "search_fanout",
            "event": "fetched",
            "detail": f"{len(found)} results from {len(jobs)} parallel calls",
        }],
    }


def search_reason(state: ResearchState) -> dict:
    """The LLM decides which tool to call next, or says it has enough."""
    reason = stop_reason(state)
    if reason:
        return {
            "search_messages": [AIMessage(content=f"Search stopped: {reason}")],
            "agent_trace": [{
                "agent": "search_agent",
                "event": "stopped",
                "detail": reason,
            }],
        }

    llm = get_llm(0.1, tools=SEARCH_TOOLS)
    messages = [
        SystemMessage(content=SEARCH_AGENT_PROMPT),
        HumanMessage(content=_search_context(state)),
        *state.search_messages,
    ]
    response = llm.invoke(messages)

    return {
        "search_messages": [response],
        "total_cost": state.total_cost + usage_cost(response),
        "agent_trace": [{
            "agent": "search_agent",
            "event": "reason",
            "detail": f"iteration={state.search_iterations}",
        }],
    }


def _execute_call(call: dict) -> tuple[ToolMessage, list[Source], str, str]:
    name = call.get("name", "")
    args = call.get("args", {}) or {}
    tool_fn = _TOOL_REGISTRY.get(name)
    found: list[Source] = []
    error = ""

    if tool_fn is None:
        content = json.dumps({"error": f"unknown tool: {name}"})
        error = f"search tool '{name}' is not registered"
    else:
        try:
            content = tool_fn.invoke(args)
            for item in json.loads(content):
                try:
                    found.append(Source(**item))
                except Exception:
                    continue
        except Exception as exc:
            content = json.dumps({"error": f"{type(exc).__name__}: {exc}"})
            error = f"{name} failed: {type(exc).__name__}: {exc}"

    message = ToolMessage(
        content=content,
        tool_call_id=call.get("id", ""),
        name=name,
    )
    return message, found, error, name


def execute_search_tools(state: ResearchState) -> dict:
    """Execute the tool calls from the last AI message concurrently."""
    last = state.search_messages[-1] if state.search_messages else None
    calls = getattr(last, "tool_calls", []) or []

    if calls:
        with ThreadPoolExecutor(
            max_workers=min(settings.max_search_workers, len(calls))
        ) as pool:
            results = list(pool.map(_execute_call, calls))
    else:
        results = []

    tool_messages = [message for message, _, _, _ in results]
    new_sources = [source for _, sources, _, _ in results for source in sources]
    tool_errors = [error for _, _, error, _ in results if error]

    return {
        "search_messages": tool_messages,
        "raw_sources": _deduplicate(state.raw_sources + new_sources),
        "search_iterations": state.search_iterations + 1,
        "errors": state.errors + tool_errors,
        "agent_trace": [
            {"agent": "search_agent", "event": "tool", "detail": name}
            for _, _, _, name in results
        ],
    }


def route_after_reason(state: ResearchState) -> str:
    if stop_reason(state):
        return "curate"
    if state.search_iterations >= settings.search_max_iterations:
        return "curate"

    last = state.search_messages[-1] if state.search_messages else None
    if getattr(last, "tool_calls", None):
        return "tools"
    return "curate"


def _fallback_sources(raw: list[Source]) -> list[Source]:
    curated = _deduplicate(raw)[: settings.max_sources_per_run]
    for index, source in enumerate(curated, start=1):
        if not source.citation_key:
            source.citation_key = f"source_{index}"
    return curated


def curate_sources(state: ResearchState) -> dict:
    """Rank, dedupe, and assign citation keys to everything the agent found."""
    if not state.raw_sources:
        return {
            "sources": [],
            "status": "no_sources",
            "errors": state.errors + ["Search agent found no sources"],
            "agent_trace": [{
                "agent": "curator",
                "event": "empty",
                "detail": "no raw sources",
            }],
        }

    raw = state.raw_sources
    cost = 0.0
    errors = state.errors
    reason = stop_reason(state)

    if reason:
        curated = _fallback_sources(raw)
        notes = f"Curator skipped: {reason}"
        event = "skipped"
    else:
        source_text = "\n\n".join(
            f"[{i}] Title: {s.title}\nAuthors: {', '.join(s.authors)}\n"
            f"URL: {s.url}\nDate: {s.published_date}\nAbstract: {s.content_snippet[:300]}"
            for i, s in enumerate(raw)
        )
        try:
            msg = get_llm(0.1).invoke([
                SystemMessage(content=CURATOR_PROMPT),
                HumanMessage(content=f"Topic: {state.topic}\n\nRaw sources:\n{source_text}"),
            ])
            cost = usage_cost(msg)
            parsed = parse_llm_json(msg.content)
            items = parsed.get("sources", [])

            curated = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                try:
                    source = Source(**item)
                except Exception:
                    continue
                source.source_type = source.source_type or "web"
                if not source.citation_key:
                    source.citation_key = f"source_{len(curated) + 1}"
                curated.append(source)

            curated = _deduplicate(curated)[: settings.max_sources_per_run]
            if items and not curated:
                raise ValueError("curator returned no valid sources")

            notes = parsed.get("notes", "")
            event = "curated" if curated else "empty"
        except Exception as exc:
            # Do not lose an entire run because the curator returned bad JSON.
            curated = _fallback_sources(raw)
            notes = f"Curator fallback: {type(exc).__name__}"
            errors = state.errors + [f"Source curation failed: {type(exc).__name__}: {exc}"]
            event = "fallback"

    if not curated:
        # The curator rejected every result as irrelevant. Keep an honest
        # no_sources stop instead of writing from off-topic material.
        errors = errors + ["Source curation found no relevant sources"]

    return {
        "sources": curated,
        "notes": (state.notes + "\n\n" + notes).strip(),
        "status": "writing" if curated else "no_sources",
        "errors": errors,
        "total_cost": state.total_cost + cost,
        "agent_trace": [{
            "agent": "curator",
            "event": event,
            "detail": f"{len(curated)} sources from {len(raw)} raw",
        }],
    }


def build_search_agent():
    builder = StateGraph(ResearchState)

    builder.add_node("fan_out", fan_out)
    builder.add_node("reason", search_reason)
    builder.add_node("tools", execute_search_tools)
    builder.add_node("curate", curate_sources)

    builder.add_edge(START, "fan_out")
    builder.add_edge("fan_out", "reason")
    builder.add_conditional_edges(
        "reason",
        route_after_reason,
        {"tools": "tools", "curate": "curate"},
    )
    builder.add_edge("tools", "reason")
    builder.add_edge("curate", END)

    return builder.compile()


_search_agent = build_search_agent()


def searcher_node(state: ResearchState) -> dict:
    """Top-level node wrapper: run the search agent subgraph.

    Only the fields this subgraph owns are returned. In particular,
    ``agent_trace`` is sliced to the entries added by this run so the
    top-level ``operator.add`` reducer does not duplicate earlier entries.
    A supervisor repair round starts with a fresh ReAct transcript.
    """
    start = time.perf_counter()
    reason = stop_reason(state)
    if reason:
        return {
            "status": stopped_status(reason),
            "stop_reason": reason,
            "handoff": None,
            "agent_results": [
                AgentResult(
                    agent="search_agent",
                    status="failed",
                    error=reason,
                    latency_ms=elapsed_ms(start),
                )
            ],
            "agent_trace": [{
                "agent": "search_agent",
                "event": "stopped",
                "detail": reason,
            }],
        }

    is_repair = bool(state.handoff and state.handoff.to == "searcher")
    agent_state = (
        state.model_copy(update={"search_messages": [], "search_iterations": 0})
        if is_repair
        else state
    )

    trace_start = len(state.agent_trace)
    try:
        result = _search_agent.invoke(agent_state)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        return {
            "status": "no_sources" if not state.sources else state.status,
            "handoff": None,
            "errors": state.errors + [f"Search agent failed: {error}"],
            "agent_results": [
                AgentResult(
                    agent="search_agent",
                    status="failed",
                    error=error,
                    latency_ms=elapsed_ms(start),
                )
            ],
            "agent_trace": [{
                "agent": "search_agent",
                "event": "failed",
                "detail": error[:300],
            }],
        }

    keys = (
        "sources",
        "notes",
        "status",
        "errors",
        "search_messages",
        "search_iterations",
        "raw_sources",
        "total_cost",
    )
    update = {key: result[key] for key in keys if key in result}
    update["agent_trace"] = result.get("agent_trace", [])[trace_start:]
    update["handoff"] = None
    update["total_latency_ms"] = state.total_latency_ms + elapsed_ms(start)

    total_cost = update.get("total_cost", state.total_cost)
    cost = total_cost - state.total_cost
    reason = "budget" if 0 < state.max_budget <= total_cost else stop_reason(state)
    if reason:
        update["status"] = stopped_status(reason)
        update["stop_reason"] = reason

    sources = update.get("sources", [])
    new_errors = update.get("errors", [])[len(state.errors):]
    if reason:
        status, error = "failed", reason
    elif not sources:
        status, error = "failed", (new_errors[-1] if new_errors else "no sources found")
    elif new_errors:
        status, error = "partial", new_errors[-1]
    else:
        status, error = "ok", ""

    update["agent_results"] = [
        AgentResult(
            agent="search_agent",
            status=status,
            summary=(
                f"{len(sources)} sources, round={state.search_round + 1}, "
                f"iterations={update.get('search_iterations', 0)}"
            ),
            error=error,
            cost_usd=cost,
            latency_ms=elapsed_ms(start),
        )
    ]
    return update
