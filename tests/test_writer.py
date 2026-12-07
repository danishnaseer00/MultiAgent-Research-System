from app.agents.writer import writer_node
from app.state import Source


def _make_state(state, sources_data):
    sources = [Source(**s) for s in sources_data]
    return state.model_copy(update={"sources": sources, "notes": "Research notes on LoRA."})


def test_writer_returns_latex(research_state):
    sources = [
        Source(title="LoRA Paper", authors=["Hu et al."], url="https://arxiv.org/abs/2106.09685",
               source_type="arxiv", citation_key="hu2021lora"),
        Source(title="QLoRA", authors=["Dettmers et al."], url="https://arxiv.org/abs/2305.14314",
               source_type="arxiv", citation_key="dettmers2023qlora"),
    ]
    state = research_state.model_copy(update={"sources": sources, "notes": "Research notes on LoRA."})
    result = writer_node(state)

    assert "latex_content" in result
    assert len(result["latex_content"]) > 100


def test_writer_latex_has_required_elements(research_state):
    sources = [
        Source(title="LoRA Paper", authors=["Hu et al."], url="https://arxiv.org/abs/2106.09685",
               source_type="arxiv", citation_key="hu2021lora"),
    ]
    state = research_state.model_copy(update={"sources": sources, "notes": "Notes."})
    result = writer_node(state)

    latex = result["latex_content"]
    assert "\\documentclass" in latex
    assert "\\begin{abstract}" in latex
    assert "\\end{abstract}" in latex
    assert "\\cite{hu2021lora}" in latex
    assert "\\bibitem{hu2021lora}" in latex
    assert "\\begin{thebibliography}" in latex


def test_writer_sets_status_to_reviewing(research_state):
    state = research_state.model_copy(update={
        "sources": [Source(title="Test", authors=["A"], url="https://x.com", citation_key="test")],
        "notes": "Notes.",
    })
    result = writer_node(state)
    assert result["status"] == "reviewing"


def test_writer_incorporates_revision_feedback(research_state):
    sources = [Source(title="Test", authors=["A"], url="https://x.com", citation_key="test")]
    state = research_state.model_copy(update={
        "sources": sources,
        "notes": "Notes.",
        "revision_count": 1,
        "review_feedback": "Needs more technical depth in Section 3.",
        "review_score": 65,
    })
    result = writer_node(state)
    assert "latex_content" in result
    assert len(result["latex_content"]) > 50


def test_writer_skips_compile_when_disabled(research_state):
    state = research_state.model_copy(update={
        "sources": [Source(title="Test", authors=["A"], url="https://x.com", citation_key="test")],
        "notes": "Notes.",
    })
    result = writer_node(state)

    assert result["compile_ok"] is True
    assert result["compile_attempts"] == 1


def test_writer_trace_is_not_duplicated_on_revision(research_state):
    state = research_state.model_copy(update={
        "sources": [Source(title="Test", authors=["A"], url="https://x.com", citation_key="test")],
        "notes": "Notes.",
    })
    first = writer_node(state)
    assert len(first["agent_trace"]) == 2  # draft + skipped compile

    revision_state = state.model_copy(update={
        **first,
        "revision_count": 1,
        "review_feedback": "Add more detail.",
    })
    second = writer_node(revision_state)

    # Only this run's events, not the previous pass re-emitted.
    assert len(second["agent_trace"]) == 2


def test_writer_repairs_after_compile_failure(monkeypatch, research_state):
    from app.agents import writer as writer_module
    from app.config import settings

    monkeypatch.setattr(settings, "compile_pdfs", True)
    monkeypatch.setattr(writer_module, "pdflatex_available", lambda: True)

    outcomes = iter([
        (False, "! Undefined control sequence."),
        (True, "ok"),
    ])
    monkeypatch.setattr(writer_module, "compile_latex", lambda latex: next(outcomes))

    state = research_state.model_copy(update={
        "sources": [Source(title="Test", authors=["A"], url="https://x.com", citation_key="test")],
        "notes": "Notes.",
    })
    result = writer_module.writer_node(state)

    assert result["compile_ok"] is True
    assert result["compile_attempts"] == 2
    assert any(
        event.get("event") == "repair"
        for event in result.get("agent_trace", [])
    )
