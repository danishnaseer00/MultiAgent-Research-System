import re
from langchain_mistralai import ChatMistralAI
from langchain_core.messages import SystemMessage, HumanMessage
from app.config import settings
from app.state import ResearchState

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


def writer_node(state: ResearchState) -> dict:
    revision_context = ""
    if state.revision_count > 0 and state.review_feedback:
        revision_context = (
            f"\n\n## Revision requested (attempt {state.revision_count}/{state.max_revisions})\n"
            f"Previous review feedback to address:\n{state.review_feedback}\n"
            f"Previous score: {state.review_score}/100\n\n"
            "Fix ALL issues mentioned above. Improve the paper until it would score 80+."
        )

    sources_text = "\n\n".join(
        f"Key: {s.citation_key}\n"
        f"Title: {s.title}\n"
        f"Authors: {', '.join(s.authors)}\n"
        f"Year: {s.published_date[:4]}\n"
        f"URL: {s.url}\n"
        f"Abstract: {s.content_snippet[:400]}"
        for s in state.sources
    )

    llm = ChatMistralAI(
        model=settings.mistral_model,
        api_key=settings.mistral_api_key,
        temperature=0.2,
    )

    msg = llm.invoke([
        SystemMessage(content=WRITER_PROMPT),
        HumanMessage(content=f"Topic: {state.topic}\n\n"
                             f"Research notes: {state.notes}\n\n"
                             f"Available sources with citation keys:\n{sources_text}"
                             f"{revision_context}"),
    ])

    latex = msg.content.strip()
    if latex.startswith("```"):
        latex = latex.split("\n", 1)[-1]
        latex = latex.rsplit("\n", 1)[0]
        if latex.endswith("```"):
            latex = latex[:-3].strip()
        if latex.startswith("latex"):
            latex = latex[5:].strip()

    latex = _ensure_latex_structure(latex)

    return {
        "latex_content": latex,
        "status": "reviewing",
    }
