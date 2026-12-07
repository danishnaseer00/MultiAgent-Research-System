from app.agents.searcher import curate_sources, fan_out, searcher_node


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


def test_search_agent_calls_tools(research_state):
    state = research_state.model_copy(update={"search_plan": ["LoRA fine-tuning"]})
    result = searcher_node(state)

    assert result["search_iterations"] >= 1
    assert any(getattr(message, "type", "") == "tool" for message in result["search_messages"])


def test_curator_handles_no_sources(research_state):
    result = curate_sources(research_state)

    assert result["status"] == "no_sources"
    assert result["sources"] == []
    assert result["errors"]


def test_curator_falls_back_to_raw_sources(monkeypatch, research_state):
    from app.agents import searcher as searcher_module
    from app.state import Source

    raw = Source(
        title="Fallback paper",
        authors=["A. Author"],
        url="https://example.com/fallback",
        citation_key="",
    )
    state = research_state.model_copy(update={"raw_sources": [raw]})

    def bad_parse(_content):
        raise ValueError("bad json")

    monkeypatch.setattr(searcher_module, "parse_llm_json", bad_parse)
    result = searcher_module.curate_sources(state)

    assert len(result["sources"]) == 1
    assert result["sources"][0].citation_key
    assert result["errors"]


def test_curator_rejects_all_sources_as_no_sources(monkeypatch, research_state):
    from app.agents import searcher as searcher_module
    from app.state import Source

    state = research_state.model_copy(update={"raw_sources": [
        Source(title="Off-topic paper", url="https://example.com/off-topic"),
    ]})

    monkeypatch.setattr(
        searcher_module,
        "parse_llm_json",
        lambda _content: {"sources": [], "notes": "Nothing is relevant."},
    )
    result = searcher_module.curate_sources(state)

    assert result["status"] == "no_sources"
    assert result["sources"] == []
    assert result["agent_trace"][0]["event"] == "empty"
    assert "no relevant sources" in result["errors"][-1]


def test_fan_out_fetches_planned_queries_in_parallel(research_state):
    state = research_state.model_copy(update={"search_plan": ["LoRA", "QLoRA"]})
    result = fan_out(state)

    assert len(result["raw_sources"]) == 1
    assert result["agent_trace"][0]["agent"] == "search_fanout"


def test_fan_out_skips_supervisor_repair_rounds(research_state):
    state = research_state.model_copy(update={
        "search_plan": ["LoRA"],
        "search_round": 1,
    })
    assert fan_out(state) == {}


def test_searcher_stops_when_budget_is_exhausted(research_state):
    state = research_state.model_copy(update={"max_budget": 0.1, "total_cost": 0.2})
    result = searcher_node(state)

    assert result["status"] == "budget_exhausted"
    assert result["stop_reason"] == "budget"
    assert result["agent_results"][0].status == "failed"


def test_curator_skips_llm_when_budget_is_exhausted(research_state):
    from app.state import Source

    state = research_state.model_copy(update={
        "raw_sources": [Source(title="Fallback paper", url="https://example.com")],
        "max_budget": 0.1,
        "total_cost": 0.2,
    })
    result = curate_sources(state)

    assert result["sources"][0].citation_key
    assert result["agent_trace"][0]["event"] == "skipped"


def test_searcher_repair_round_resets_transcript(research_state):
    from langchain_core.messages import AIMessage, ToolMessage

    from app.state import Handoff, Source

    prior_ai = AIMessage(
        content="old transcript",
        tool_calls=[{
            "name": "arxiv_search",
            "args": {"query": "old query"},
            "id": "old_call",
        }],
    )
    prior_tool = ToolMessage(
        content="[]",
        tool_call_id="old_call",
        name="arxiv_search",
    )

    state = research_state.model_copy(update={
        "search_plan": ["LoRA fine-tuning"],
        "sources": [Source(title="Old", citation_key="old")],
        "raw_sources": [Source(title="Old raw", citation_key="old_raw")],
        "search_messages": [prior_ai, prior_tool],
        "search_iterations": 2,
        "search_round": 1,
        "handoff": Handoff(
            to="searcher",
            objective="Find a source that supports the adapter-placement claim.",
            reason="source_gap",
            done_when="The claim is backed by a retrieved source.",
        ),
    })

    result = searcher_node(state)

    assert result["handoff"] is None
    assert result["search_iterations"] < 3
    assert all(
        "old transcript" not in str(getattr(message, "content", ""))
        for message in result["search_messages"]
    )
    assert result["agent_results"][0].agent == "search_agent"
    assert "round=2" in result["agent_results"][0].summary
    assert len(result["sources"]) >= 2
