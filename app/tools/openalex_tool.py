import httpx
from app.state import Source

OPENALEX_BASE = "https://api.openalex.org"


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
        url = doi or result.get("open_access", {}).get("oa_url", "")
        pub_date = result.get("publication_date", "")

        source = Source(
            title=result.get("title", ""),
            authors=authors,
            url=url,
            source_type="openalex",
            published_date=pub_date or "",
            content_snippet=result.get("abstract_inverted_index", ""),  # placeholder
            citation_key=f"openalex_{result.get('id', '').split('/')[-1]}",
        )
        sources.append(source)

    return sources
