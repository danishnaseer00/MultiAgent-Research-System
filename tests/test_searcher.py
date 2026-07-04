from app.agents.searcher import searcher_node


def test_searcher_returns_sources(research_state):
    state = research_state.model_copy(update={"search_plan": ["LoRA fine-tuning"]})
    result = searcher_node(state)

    assert "sources" in result
    assert len(result["sources"]) >= 2


def test_searcher_sources_have_required_fields(research_state):
    state = research_state.model_copy(update={"search_plan": ["LoRA fine-tuning"]})
    result = searcher_node(state)

    for src in result["sources"]:
        assert src.title, "Source missing title"
        assert src.authors, "Source missing authors"
        assert src.url, "Source missing URL"
        assert src.citation_key, "Source missing citation_key"


def test_searcher_sets_status_to_writing(research_state):
    state = research_state.model_copy(update={"search_plan": ["LoRA fine-tuning"]})
    result = searcher_node(state)
    assert result["status"] == "writing"
