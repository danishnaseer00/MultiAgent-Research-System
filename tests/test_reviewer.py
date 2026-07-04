from app.state import Source
from app.agents.reviewer import reviewer_node


def test_reviewer_returns_score(research_state):
    sources = [Source(title="LoRA Paper", authors=["Hu et al."], url="https://arxiv.org/abs/2106.09685",
                       source_type="arxiv", citation_key="hu2021lora")]
    state = research_state.model_copy(update={
        "sources": sources,
        "latex_content": "\\documentclass{article}\\begin{document}Test\\end{document}",
    })
    result = reviewer_node(state)

    assert "review_score" in result
    assert isinstance(result["review_score"], (int, float))
    assert 0 <= result["review_score"] <= 100


def test_reviewer_returns_feedback(research_state):
    sources = [Source(title="LoRA Paper", authors=["Hu et al."], url="https://arxiv.org/abs/2106.09685",
                       source_type="arxiv", citation_key="hu2021lora")]
    state = research_state.model_copy(update={
        "sources": sources,
        "latex_content": "\\documentclass{article}\\begin{document}Test\\end{document}",
    })
    result = reviewer_node(state)

    assert "review_feedback" in result
    assert len(result["review_feedback"]) > 0


def test_reviewer_increments_revision_count(research_state):
    sources = [Source(title="LoRA Paper", authors=["Hu et al."], url="https://arxiv.org/abs/2106.09685",
                       source_type="arxiv", citation_key="hu2021lora")]
    state = research_state.model_copy(update={
        "sources": sources,
        "latex_content": "\\documentclass{article}\\begin{document}Test\\end{document}",
        "revision_count": 0,
    })
    result = reviewer_node(state)
    assert result["revision_count"] == 1
