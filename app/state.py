from pydantic import BaseModel, Field
from datetime import datetime, timezone


class Source(BaseModel):
    title: str
    authors: list[str] = []
    url: str = ""
    source_type: str = "web"
    published_date: str = ""
    content_snippet: str = ""
    citation_key: str = ""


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
    max_budget: float = 0.50
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
