from app.agents.reviewer import aggregate_reviews, citation_checker, reviewer_node
from app.state import AgentReview, Source


def _source(citation_key: str = "hu2021lora") -> Source:
    return Source(
        title="LoRA Paper",
        authors=["Hu et al."],
        url="https://arxiv.org/abs/2106.09685",
        source_type="arxiv",
        citation_key=citation_key,
    )


def test_reviewer_returns_score(research_state):
    state = research_state.model_copy(update={
        "sources": [_source()],
        "latex_content": "\\documentclass{article}\\begin{document}Test\\end{document}",
    })
    result = reviewer_node(state)

    assert "review_score" in result
    assert isinstance(result["review_score"], (int, float))
    assert 0 <= result["review_score"] <= 100


def test_reviewer_returns_feedback(research_state):
    state = research_state.model_copy(update={
        "sources": [_source()],
        "latex_content": "\\documentclass{article}\\begin{document}Test\\end{document}",
    })
    result = reviewer_node(state)

    assert "review_feedback" in result
    assert len(result["review_feedback"]) > 0


def test_reviewer_increments_revision_count(research_state):
    state = research_state.model_copy(update={
        "sources": [_source()],
        "latex_content": "\\documentclass{article}\\begin{document}Test\\end{document}",
        "revision_count": 0,
    })
    result = reviewer_node(state)
    assert result["revision_count"] == 1


def test_reviewer_runs_three_dimensions(research_state):
    state = research_state.model_copy(update={
        "sources": [_source()],
        "latex_content": "\\documentclass{article}\\begin{document}Test\\end{document}",
    })
    result = reviewer_node(state)

    assert set(result["review_dimensions"]) == {"citation", "fact", "style"}

    agents = {event["agent"] for event in result["agent_trace"]}
    assert {
        "citation_checker",
        "fact_checker",
        "style_checker",
        "review_aggregator",
    } <= agents


def test_reviewer_trace_is_not_duplicated_on_re_review(research_state):
    state = research_state.model_copy(update={
        "sources": [_source()],
        "latex_content": "\\\\documentclass{article}\\\\begin{document}Test\\\\end{document}",
    })
    first = reviewer_node(state)
    assert len(first["agent_trace"]) == 4  # three checkers + aggregator

    second_state = state.model_copy(update={**first, "latex_content": state.latex_content})
    second = reviewer_node(second_state)

    assert len(second["agent_trace"]) == 4


def test_citation_checker_accepts_clean_paper(research_state):
    latex = (
        r"\documentclass{article}\begin{document}"
        r"LoRA works \cite{hu2021lora}."
        r"\begin{thebibliography}{9}"
        r"\bibitem{hu2021lora} Hu et al., LoRA, 2021."
        r"\end{thebibliography}\end{document}"
    )
    state = research_state.model_copy(update={
        "sources": [_source("hu2021lora")],
        "latex_content": latex,
    })
    result = citation_checker(state)

    assert result["citation_review"].score == 100
    assert result["citation_review"].issues == []


def test_citation_checker_flags_fabricated_citation(research_state):
    latex = (
        r"\documentclass{article}\begin{document}"
        r"Fabricated \cite{fake2024}."
        r"\begin{thebibliography}{9}"
        r"\bibitem{fake2024} Fake, 2024."
        r"\end{thebibliography}\end{document}"
    )
    state = research_state.model_copy(update={
        "sources": [_source("hu2021lora")],
        "latex_content": latex,
    })
    result = citation_checker(state)

    assert result["citation_review"].score < 100
    assert any(
        "fabricated" in issue.problem.lower()
        for issue in result["citation_review"].issues
    )


def test_citation_checker_flags_missing_bibitem(research_state):
    latex = r"\documentclass{article}\begin{document}LoRA \cite{hu2021lora}.\end{document}"
    state = research_state.model_copy(update={
        "sources": [_source("hu2021lora")],
        "latex_content": latex,
    })
    result = citation_checker(state)

    assert result["citation_review"].score < 100
    assert any(
        "no matching" in issue.problem.lower()
        for issue in result["citation_review"].issues
    )


def test_aggregator_uses_available_reviews(research_state):
    state = research_state.model_copy(update={
        "citation_review": AgentReview(score=100),
        "fact_review": AgentReview(score=50, error="timeout"),
        "style_review": AgentReview(score=80),
    })
    result = aggregate_reviews(state)

    # 0.40*100 + 0.35*80 divided by 0.75 = 90.67 -> 91
    assert result["review_score"] == 91
    assert result["review_dimensions"] == {
        "citation": 100,
        "fact": 50,
        "style": 80,
    }
    assert result["revision_count"] == 1
    assert "Fact checker error" in result["review_feedback"]
