import httpx
from app.state import Source

OPENALEX_BASE = "https://api.openalex.org"


def _abstract_from_inverted_index(index: dict | None) -> str:
    """Rebuild plain text from OpenAlex's inverted abstract index.

    OpenAlex stores abstracts as ``{word: [position, ...]}``. The old code put
    that dict straight into a ``str`` field, which raised a Pydantic
    ValidationError and was silently swallowed by the searcher.
    """
    if not isinstance(index, dict) or not index:
        return ""

    positioned: list[tuple[int, str]] = []
    for word, positions in index.items():
        if not isinstance(positions, list):
            continue
        for position in positions:
            try:
                positioned.append((int(position), word))
            except (TypeError, ValueError):
                continue

    positioned.sort(key=lambda item: item[0])
    return " ".join(word for _, word in positioned)


def search_openalex(query: str, max_results: int = 5) -> list[Source]:
    params = {
        "search": query,
        "per_page": max_results,
        "sort": "publication_date:desc",
        "mailto": "research-agent@example.com",
    }

    resp = httpx.get(f"{OPENALEX_BASE}/works", params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    sources: list[Source] = []
    for result in data.get("results", []):
        authors = [
            a["author"]["display_name"]
            for a in result.get("authorships", [])
            if a.get("author")
        ]
        doi = result.get("doi", "")
        url = doi or result.get("open_access", {}).get("oa_url", "") or result.get("id", "")
        pub_date = result.get("publication_date", "")

        sources.append(Source(
            title=result.get("title", "") or "",
            authors=authors,
            url=url,
            source_type="openalex",
            published_date=pub_date or "",
            content_snippet=_abstract_from_inverted_index(
                result.get("abstract_inverted_index")
            )[:500],
            citation_key=f"openalex_{result.get('id', '').split('/')[-1]}",
        ))

    return sources
