import httpx
from app.config import settings
from app.state import Source

EXA_SEARCH_URL = "https://api.exa.ai/search"


def search_exa(query: str, max_results: int = 5) -> list[Source]:
    if not settings.exa_api_key:
        return []

    headers = {
        "Authorization": f"Bearer {settings.exa_api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "query": query,
        "num_results": max_results,
        "use_autoprompt": True,
        "type": "neural",
    }

    resp = httpx.post(EXA_SEARCH_URL, headers=headers, json=payload, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    sources: list[Source] = []
    for result in data.get("results", data.get("data", [])):
        sources.append(Source(
            title=result.get("title", ""),
            url=result.get("url", ""),
            source_type="exa",
            published_date=result.get("published_date", ""),
            content_snippet=result.get("text", "")[:500],
            citation_key=f"exa_{hash(result.get('url', ''))}",
        ))

    return sources
