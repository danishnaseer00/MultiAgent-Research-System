from langchain_mistralai import ChatMistralAI
from langchain_core.messages import SystemMessage, HumanMessage
from app.config import settings
from app.state import ResearchState, Source
from app.tools.arxiv_tool import search_arxiv
from app.tools.openalex_tool import search_openalex
from app.tools.exa_tool import search_exa
from app.json_utils import parse_llm_json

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
    key = raw.lower().strip().rstrip(".")
    return _SOURCE_TYPE_ALIASES.get(key, "web")

SEARCHER_PROMPT = """You are a research source curator. Given a research topic and a list of raw search results from ArXiv, OpenAlex, and Exa, your job is to:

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


def _deduplicate(sources: list[Source]) -> list[Source]:
    seen_titles: set[str] = set()
    unique: list[Source] = []
    for s in sources:
        key = s.title.lower().strip().rstrip(".")
        if key not in seen_titles:
            seen_titles.add(key)
            unique.append(s)
    return unique


def searcher_node(state: ResearchState) -> dict:
    budget = state.max_budget

    if budget < 0.25:
        max_per_query = 2
        include_exa = False
        query_limit = 3
    elif budget < 0.50:
        max_per_query = 5
        include_exa = False
        query_limit = 5
    elif budget < 1.00:
        max_per_query = 8
        include_exa = True
        query_limit = 8
    else:
        max_per_query = 15
        include_exa = True
        query_limit = 99

    queries = state.search_plan[:query_limit]
    raw_sources: list[Source] = []

    for query in queries:
        try:
            raw_sources.extend(search_arxiv(query, max_results=max_per_query))
        except Exception:
            pass

        try:
            raw_sources.extend(search_openalex(query, max_results=max_per_query))
        except Exception:
            pass

        if include_exa:
            try:
                raw_sources.extend(search_exa(query))
            except Exception:
                pass

    raw_sources = _deduplicate(raw_sources)

    if not raw_sources:
        return {
            "sources": [],
            "status": "no_sources",
            "errors": ["No sources found for any query"],
        }

    llm = ChatMistralAI(
        model=settings.mistral_model,
        api_key=settings.mistral_api_key,
        temperature=0.1,
    )

    source_text = "\n\n".join(
        f"[{i}] Title: {s.title}\nAuthors: {', '.join(s.authors)}\n"
        f"URL: {s.url}\nDate: {s.published_date}\nAbstract: {s.content_snippet[:300]}"
        for i, s in enumerate(raw_sources)
    )

    msg = llm.invoke([
        SystemMessage(content=SEARCHER_PROMPT),
        HumanMessage(content=f"Topic: {state.topic}\n\nRaw sources:\n{source_text}"),
    ])

    parsed = parse_llm_json(msg.content)

    for s in parsed["sources"]:
        s["source_type"] = _normalize_source_type(s.get("source_type", "web"))
    curated = [Source(**s) for s in parsed["sources"]]

    return {
        "sources": curated,
        "notes": state.notes + "\n\n" + parsed.get("notes", ""),
        "status": "writing",
    }
