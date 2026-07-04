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
