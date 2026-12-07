import re
import time

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from app.config import settings
from app.llm import elapsed_ms, get_llm, stop_reason, stopped_status, usage_cost
from app.state import AgentResult, ResearchState
from app.tools.latex import compile_latex, pdflatex_available

WRITER_PROMPT = r"""You are an academic AI research paper writer. Given a topic, curated sources with citation keys, and research notes, produce a complete LaTeX paper.

## Rules
1. Use ONLY the provided sources. Never fabricate citations.
2. Every factual claim MUST be backed by a \cite{} reference to one of the provided sources.
3. Use proper LaTeX formatting throughout.
4. Follow standard academic paper structure.

## Paper structure
1. \documentclass{article} at the top
2. \title{} and \author{}
3. \begin{document}
4. \maketitle
5. \begin{abstract} ... \end{abstract}
6. \section{Introduction} — context, problem, contributions
7. \section{Related Work} — organized by theme, with \cite{} for each
8. \section{Background / Preliminaries} — technical foundations
9. \section{Method / Approach} — how things work
10. \section{Discussion} — implications, limitations
11. \section{Conclusion and Future Work}
12. \begin{thebibliography}{99} with \bibitem entries at the end

## Bibliography format
Include a \begin{thebibliography}{99} section at the end with all cited works.
Each entry: \bibitem{citation_key} Author, "Title," Journal/Conference, Year.
Include ALL used citation keys. Use the actual source metadata provided.

## Language
Technical, precise, formal academic tone. No fluff. Every sentence should carry information.

Return ONLY the raw LaTeX content. No markdown fences, no explanations."""

REPAIR_PROMPT = r"""You are a LaTeX repair agent. You receive a paper and the log from a failed pdflatex compile. Fix ONLY the LaTeX errors in the log. Do not change the paper's content, citations, or structure unless required to make it compile.

Return ONLY the corrected raw LaTeX. No markdown fences, no explanations."""

_LATEX_REQUIRED = [
    (r"\\documentclass", r"\documentclass{article}"),
    (r"\\begin\{document\}", r"\begin{document}"),
    (r"\\end\{document\}", r"\end{document}"),
    (r"\\maketitle", r"\maketitle"),
]


def _ensure_latex_structure(latex: str) -> str:
    latex = latex.strip()

    # Ensure \maketitle comes before \begin{abstract}
    mt = latex.find(r"\maketitle")
    ab = latex.find(r"\begin{abstract}")
    ae = latex.find(r"\end{abstract}")
    if mt >= 0 and ab >= 0 and ae > ab and ab < mt:
        abstract_block = latex[ab:ae + len(r"\end{abstract}")]
        latex = latex[:ab] + latex[ae + len(r"\end{abstract}"):]
        insert_pos = latex.find(r"\maketitle") + len(r"\maketitle")
        latex = latex[:insert_pos] + "\n" + abstract_block + latex[insert_pos:]

    for pattern, default in _LATEX_REQUIRED:
        if not re.search(pattern, latex):
            if pattern == r"\\documentclass":
                latex = default + "\n" + latex
            elif pattern == r"\\end\{document\}":
                latex = latex + "\n" + default + "\n"
            elif pattern == r"\\begin\{document\}":
                idx = latex.find(r"\begin{")
                if idx == -1:
                    idx = latex.find(r"\title{")
                if idx == -1:
                    idx = latex.find(r"\section{")
                if idx == -1:
                    idx = len(latex)
                preamble = latex[:idx].rstrip()
                body = latex[idx:].lstrip()
                latex = preamble + "\n" + default + "\n" + body
            elif pattern == r"\\maketitle":
                idx = latex.find(r"\begin{document}")
                if idx >= 0:
                    after = latex[idx + len(r"\begin{document}"):]
                    rest = after.lstrip()
                    latex = latex[: idx + len(r"\begin{document}")] + "\n" + default + "\n" + rest
    return latex


def _clean_latex(content: str) -> str:
    latex = content.strip()
    if latex.startswith("```"):
        lines = latex.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        latex = "\n".join(lines).strip()
    return _ensure_latex_structure(latex)


def _sources_text(state: ResearchState) -> str:
    return "\n\n".join(
        f"Key: {s.citation_key}\n"
        f"Title: {s.title}\n"
        f"Authors: {', '.join(s.authors)}\n"
        f"Year: {s.published_date[:4]}\n"
        f"URL: {s.url}\n"
        f"Abstract: {s.content_snippet[:400]}"
        for s in state.sources
    )


def _revision_context(state: ResearchState) -> str:
    parts: list[str] = []

    if state.revision_count > 0 or state.review_feedback:
        parts.append(
            f"## Revision requested (attempt {state.revision_count}/{state.max_revisions})\n"
            f"Previous review feedback to address:\n{state.review_feedback}\n"
            f"Previous score: {state.review_score}/100"
        )
    if state.analyst_notes:
        parts.append(f"## Analyst findings\n{state.analyst_notes}")
    if state.handoff and state.handoff.objective:
        parts.append(
            f"## Supervisor objective\n{state.handoff.objective}\n"
            f"Done when: {state.handoff.done_when}"
        )
    if state.human_feedback:
        parts.append(f"## Human feedback\n{state.human_feedback}")

    if not parts:
        return ""
    return "\n\n" + "\n\n".join(parts) + (
        "\n\nFix ALL issues mentioned above. Improve the paper until it would score 80+."
    )


def draft_node(state: ResearchState) -> dict:
    reason = stop_reason(state)
    if reason:
        return {
            "status": stopped_status(reason),
            "stop_reason": reason,
            "agent_trace": [{
                "agent": "writer",
                "event": "stopped",
                "detail": reason,
            }],
        }

    msg = get_llm(0.2).invoke([
        SystemMessage(content=WRITER_PROMPT),
        HumanMessage(
            content=f"Topic: {state.topic}\n\n"
                    f"Research notes: {state.notes}\n\n"
                    f"Available sources with citation keys:\n{_sources_text(state)}"
                    f"{_revision_context(state)}"
        ),
    ])

    latex = _clean_latex(msg.content)

    return {
        "latex_content": latex,
        "status": "reviewing",
        "compile_attempts": 0,
        "compile_ok": False,
        "compile_log": "",
        "total_cost": state.total_cost + usage_cost(msg),
        "agent_trace": [{
            "agent": "writer",
            "event": "draft",
            "detail": f"{len(latex)} chars, revision={state.revision_count}",
        }],
    }


def compile_node(state: ResearchState) -> dict:
    attempts = state.compile_attempts + 1

    if not settings.compile_pdfs:
        return {
            "compile_ok": True,
            "compile_log": "PDF compilation disabled by configuration",
            "compile_attempts": attempts,
            "agent_trace": [{
                "agent": "writer",
                "event": "compile_skipped",
                "detail": "compile_pdfs=false",
            }],
        }

    if not pdflatex_available():
        return {
            "compile_ok": True,
            "compile_log": "pdflatex not available; compile step skipped",
            "compile_attempts": attempts,
            "agent_trace": [{
                "agent": "writer",
                "event": "compile_skipped",
                "detail": "pdflatex not on PATH",
            }],
        }

    ok, log = compile_latex(state.latex_content)

    errors = state.errors
    if not ok and attempts >= settings.max_compile_attempts:
        errors = state.errors + [f"LaTeX compilation failed after {attempts} attempts"]

    return {
        "compile_ok": ok,
        "compile_log": log,
        "compile_attempts": attempts,
        "errors": errors,
        "agent_trace": [{
            "agent": "writer",
            "event": "compile",
            "detail": f"attempt={attempts} ok={ok}",
        }],
    }


def repair_node(state: ResearchState) -> dict:
    reason = stop_reason(state)
    if reason:
        return {
            "stop_reason": reason,
            "agent_trace": [{
                "agent": "writer",
                "event": "repair_skipped",
                "detail": reason,
            }],
        }

    msg = get_llm(0.0).invoke([
        SystemMessage(content=REPAIR_PROMPT),
        HumanMessage(
            content=f"--- LATEX ---\n{state.latex_content}\n\n"
                    f"--- COMPILE LOG ---\n{state.compile_log[-3000:]}"
        ),
    ])

    latex = _clean_latex(msg.content)

    return {
        "latex_content": latex,
        "total_cost": state.total_cost + usage_cost(msg),
        "agent_trace": [{
            "agent": "writer",
            "event": "repair",
            "detail": f"attempt={state.compile_attempts}",
        }],
    }


def route_after_draft(state: ResearchState) -> str:
    return "done" if state.stop_reason else "compile"


def route_after_compile(state: ResearchState) -> str:
    if state.stop_reason or state.compile_ok:
        return "done"
    if state.compile_attempts >= settings.max_compile_attempts:
        return "done"
    return "repair"


def route_after_repair(state: ResearchState) -> str:
    return "done" if state.stop_reason else "compile"


def build_writer_agent():
    builder = StateGraph(ResearchState)

    builder.add_node("draft", draft_node)
    builder.add_node("compile", compile_node)
    builder.add_node("repair", repair_node)

    builder.add_edge(START, "draft")
    builder.add_conditional_edges(
        "draft",
        route_after_draft,
        {"compile": "compile", "done": END},
    )
    builder.add_conditional_edges(
        "compile",
        route_after_compile,
        {"repair": "repair", "done": END},
    )
    builder.add_conditional_edges(
        "repair",
        route_after_repair,
        {"compile": "compile", "done": END},
    )

    return builder.compile()


_writer_agent = build_writer_agent()


def writer_node(state: ResearchState) -> dict:
    """Top-level node wrapper: run the writer agent subgraph.

    Returns only writer-owned fields plus the trace entries added by this run,
    so a revision pass does not re-emit the previous pass's trace.
    """
    start = time.perf_counter()
    reason = stop_reason(state)
    if reason:
        return {
            "status": stopped_status(reason),
            "stop_reason": reason,
            "handoff": None,
            "agent_results": [
                AgentResult(
                    agent="writer",
                    status="failed",
                    error=reason,
                    latency_ms=elapsed_ms(start),
                )
            ],
            "agent_trace": [{
                "agent": "writer",
                "event": "stopped",
                "detail": reason,
            }],
        }

    trace_start = len(state.agent_trace)
    try:
        result = _writer_agent.invoke(state)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        return {
            "status": "reviewing",
            "handoff": None,
            "errors": state.errors + [f"Writer agent failed: {error}"],
            "agent_results": [
                AgentResult(
                    agent="writer",
                    status="failed",
                    error=error,
                    latency_ms=elapsed_ms(start),
                )
            ],
            "agent_trace": [{
                "agent": "writer",
                "event": "failed",
                "detail": error[:300],
            }],
        }

    keys = (
        "latex_content",
        "status",
        "compile_attempts",
        "compile_ok",
        "compile_log",
        "errors",
        "total_cost",
        "stop_reason",
    )
    update = {key: result[key] for key in keys if key in result}
    update["agent_trace"] = result.get("agent_trace", [])[trace_start:]
    update["handoff"] = None
    update["total_latency_ms"] = state.total_latency_ms + elapsed_ms(start)

    cost = update.get("total_cost", state.total_cost) - state.total_cost
    stop = update.get("stop_reason", "")
    compile_ok = bool(update.get("compile_ok"))
    if stop:
        status, error = "failed", stop
    elif compile_ok:
        status, error = "ok", ""
    else:
        status, error = "partial", update.get("compile_log", "")[-300:]

    update["agent_results"] = [
        AgentResult(
            agent="writer",
            status=status,
            summary=(
                f"{len(update.get('latex_content', ''))} chars, "
                f"compile_attempts={update.get('compile_attempts', 0)}, "
                f"compile_ok={compile_ok}"
            ),
            error=error,
            cost_usd=cost,
            latency_ms=elapsed_ms(start),
        )
    ]
    return update
