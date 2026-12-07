import hashlib

import httpx

from app.config import settings
from app.state import Source

EXA_SEARCH_URL = "https://api.exa.ai/search"


def _stable_key(url: str) -> str:
    """Exa results have no citation key. Use a stable hash, not Python's
    randomized ``hash()``, so the same URL gets the same key across restarts.
    """
    digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:8]
    return f"exa_{digest}"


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
        url = result.get("url", "")
        sources.append(Source(
            title=result.get("title", "") or "",
            authors=result.get("authors", []) or [],
            url=url,
            source_type="exa",
            published_date=result.get("published_date", "") or "",
            content_snippet=(result.get("text", "") or "")[:500],
            citation_key=_stable_key(url),
        ))

    return sources
