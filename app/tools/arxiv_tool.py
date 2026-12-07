import re

import arxiv

from app.state import Source


def search_arxiv(query: str, max_results: int = 5) -> list[Source]:
    client = arxiv.Client()
    search = arxiv.Search(query=query, max_results=max_results)

    sources: list[Source] = []
    for result in client.results(search):
        tail = result.entry_id.rstrip("/").split("/")[-1]
        citation_key = re.sub(r"v\d+$", "", tail).replace(".", "_")
        authors = [a.name for a in result.authors]
        sources.append(Source(
            title=result.title,
            authors=authors,
            url=result.entry_id,
            source_type="arxiv",
            published_date=str(result.published.date()),
            content_snippet=result.summary[:500],
            citation_key=citation_key,
        ))

    return sources
