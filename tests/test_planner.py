from app.agents.planner import planner_node


def test_planner_returns_valid_search_plan(research_state):
    result = planner_node(research_state)

    assert "search_plan" in result
    assert isinstance(result["search_plan"], list)
    assert len(result["search_plan"]) >= 2
    assert all(isinstance(q, str) for q in result["search_plan"])
    assert "LoRA" in result["search_plan"][0] or "LoRA" in str(result)


def test_planner_sets_status_to_searching(research_state):
    result = planner_node(research_state)
    assert result["status"] == "searching"


def test_planner_sets_research_notes(research_state):
    result = planner_node(research_state)
    assert "notes" in result
    assert len(result["notes"]) > 0


def test_planner_falls_back_on_bad_json(monkeypatch, research_state):
    from app.agents import planner as planner_module

    def bad_parse(_content):
        raise ValueError("bad json")

    monkeypatch.setattr(planner_module, "parse_llm_json", bad_parse)
    result = planner_module.planner_node(research_state)

    assert result["search_plan"] == [research_state.topic]
    assert result["errors"]
