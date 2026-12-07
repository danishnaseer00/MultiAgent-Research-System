from app.agents.analyst import analyst_node
from app.state import AgentReview


def test_analyst_parses_claim_findings(research_state):
    state = research_state.model_copy(update={
        "latex_content": "\\section{Introduction} LoRA freezes pre-trained weights.",
        "sources": [],
        "fact_review": AgentReview(score=55, feedback="One claim may be overstated."),
    })

    result = analyst_node(state)

    assert len(result["claims"]) == 1
    assert result["claims"][0].status == "supported"
    assert "hu2021lora" in result["claims"][0].support
    assert result["analyst_notes"].startswith("## Analyst findings")
    assert "Summary:" in result["analyst_notes"]
    assert result["handoff"] is None
    assert result["agent_results"][0].agent == "analyst"
    assert result["agent_results"][0].status == "ok"


def test_analyst_degrades_on_llm_failure(monkeypatch, research_state):
    from app.agents import analyst as analyst_module

    class Boom:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("provider down")

    monkeypatch.setattr(analyst_module, "ChatMistralAI", Boom)

    state = research_state.model_copy(update={
        "latex_content": "Some paper text.",
        "sources": [],
    })
    result = analyst_node(state)

    assert result["claims"] == []
    assert "provider down" in result["analyst_notes"]
    assert result["agent_results"][0].status == "partial"
    assert "provider down" in result["agent_results"][0].error
    assert result["agent_trace"][0]["event"] == "analyzed"


def test_analyst_skips_empty_paper(research_state):
    result = analyst_node(research_state)

    assert result["claims"] == []
    assert result["agent_results"][0].status == "failed"
    assert result["agent_trace"][0]["event"] == "skipped"
