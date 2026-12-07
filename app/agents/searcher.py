import json
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_mistralai import ChatMistralAI
from langgraph.graph import END, START, StateGraph

from app.config import settings
from app.json_utils import parse_llm_json
from app.state import AgentResult, ResearchState, Source
from app.tools.arxiv_tool import search_arxiv
from app.tools.exa_tool import search_exa
from app.tools.openalex_tool import search_openalex

_SOURCE_TYPE_ALIASES = {
    "icml": "arxiv",
    "neurips": "arxiv",
    "nips": "arxiv",
    "acl": "arxiv",
    "emnlp": "arxiv",
    "cvpr": "arxiv",
    "iclr": "arxiv",
    "aaai": "arxiv",
    "ijcai": "arxiv",
    "kdd": "arxiv",
    "sigmod": "arxiv",
    "vldb": "arxiv",
    "osdi": "arxiv",
    "nsdi": "arxiv",
    "sosp": "arxiv",
    "asplos": "arxiv",
    "pldi": "arxiv",
    "eurosys": "arxiv",
    "arxiv": "arxiv",
    "openalex": "openalex",
    "exa": "exa",
}


def _normalize_source_type(raw: str) -> str:
    key = (raw or "web").lower().strip().rstrip(".")
    return _SOURCE_TYPE_ALIASES.get(key, "web")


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
1. Start with the planned queries provided by the planner.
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
# ReAct nodes
# ---------------------------------------------------------------------------

def search_reason(state: ResearchState) -> dict:
    """The LLM decides which tool to call next, or says it has enough."""
    llm = ChatMistralAI(
        model=settings.mistral_model,
        api_key=settings.mistral_api_key,
        temperature=0.1,
    ).bind_tools(SEARCH_TOOLS)

    messages = [
        SystemMessage(content=SEARCH_AGENT_PROMPT),
        HumanMessage(content=_search_context(state)),
        *state.search_messages,
    ]
    response = llm.invoke(messages)

    return {
        "search_messages": [response],
        "agent_trace": [{
            "agent": "search_agent",
            "event": "reason",
            "detail": f"iteration={state.search_iterations}",
        }],
    }


def execute_search_tools(state: ResearchState) -> dict:
    """Execute the tool calls from the last AI message and feed results back."""
    last = state.search_messages[-1] if state.search_messages else None
    calls = getattr(last, "tool_calls", []) or []

    tool_messages: list[ToolMessage] = []
    new_sources: list[Source] = []
    trace: list[dict[str, Any]] = []
    tool_errors: list[str] = []

    for call in calls:
        name = call.get("name", "")
        args = call.get("args", {}) or {}
        tool_fn = _TOOL_REGISTRY.get(name)

        if tool_fn is None:
            content = json.dumps({"error": f"unknown tool: {name}"})
            tool_errors.append(f"search tool '{name}' is not registered")
        else:
            try:
                content = tool_fn.invoke(args)
                for item in json.loads(content):
                    try:
                        new_sources.append(Source(**item))
                    except Exception:
                        continue
            except Exception as exc:
                content = json.dumps({"error": f"{type(exc).__name__}: {exc}"})
                tool_errors.append(f"{name} failed: {type(exc).__name__}: {exc}")

        tool_messages.append(ToolMessage(
            content=content,
            tool_call_id=call.get("id", ""),
            name=name,
        ))
        trace.append({"agent": "search_agent", "event": "tool", "detail": name})

    return {
        "search_messages": tool_messages,
        "raw_sources": _deduplicate(state.raw_sources + new_sources),
        "search_iterations": state.search_iterations + 1,
        "errors": state.errors + tool_errors,
        "agent_trace": trace,
    }


def route_after_reason(state: ResearchState) -> str:
    if state.search_iterations >= settings.search_max_iterations:
        return "curate"

    last = state.search_messages[-1] if state.search_messages else None
    if getattr(last, "tool_calls", None):
        return "tools"
    return "curate"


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
    source_text = "\n\n".join(
        f"[{i}] Title: {s.title}\nAuthors: {', '.join(s.authors)}\n"
        f"URL: {s.url}\nDate: {s.published_date}\nAbstract: {s.content_snippet[:300]}"
        for i, s in enumerate(raw)
    )

    errors = state.errors
    try:
        llm = ChatMistralAI(
            model=settings.mistral_model,
            api_key=settings.mistral_api_key,
            temperature=0.1,
        )
        msg = llm.invoke([
            SystemMessage(content=CURATOR_PROMPT),
            HumanMessage(content=f"Topic: {state.topic}\n\nRaw sources:\n{source_text}"),
        ])
        parsed = parse_llm_json(msg.content)

        curated: list[Source] = []
        for item in parsed.get("sources", []):
            if not isinstance(item, dict):
                continue
            try:
                source = Source(**item)
            except Exception:
                continue
            source.source_type = _normalize_source_type(source.source_type)
            if not source.citation_key:
                source.citation_key = f"source_{len(curated) + 1}"
            curated.append(source)

        curated = _deduplicate(curated)[: settings.max_sources_per_run]
        if not curated:
            raise ValueError("curator returned no valid sources")

        notes = parsed.get("notes", "")
        event = "curated"
    except Exception as exc:
        # Do not lose an entire run because the curator returned bad JSON.
        curated = _deduplicate(raw)[: settings.max_sources_per_run]
        for index, source in enumerate(curated, start=1):
            if not source.citation_key:
                source.citation_key = f"source_{index}"
        notes = f"Curator fallback: {type(exc).__name__}"
        errors = state.errors + [f"Source curation failed: {type(exc).__name__}: {exc}"]
        event = "fallback"

    return {
        "sources": curated,
        "notes": (state.notes + "\n\n" + notes).strip(),
        "status": "writing",
        "errors": errors,
        "agent_trace": [{
            "agent": "curator",
            "event": event,
            "detail": f"{len(curated)} sources from {len(raw)} raw",
        }],
    }


def build_search_agent():
    builder = StateGraph(ResearchState)

    builder.add_node("reason", search_reason)
    builder.add_node("tools", execute_search_tools)
    builder.add_node("curate", curate_sources)

    builder.add_edge(START, "reason")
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
                AgentResult(agent="search_agent", status="failed", error=error)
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
    )
    update = {key: result[key] for key in keys if key in result}
    update["agent_trace"] = result.get("agent_trace", [])[trace_start:]
    update["handoff"] = None

    sources = update.get("sources", [])
    new_errors = update.get("errors", [])[len(state.errors):]
    if not sources:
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
        )
    ]
    return update
