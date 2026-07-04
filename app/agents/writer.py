import json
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
3. \begin{abstract} ... \end{abstract}
4. \maketitle
5. \section{Introduction} — context, problem, contributions
6. \section{Related Work} — organized by theme, with \cite{} for each
7. \section{Background / Preliminaries} — technical foundations
8. \section{Method / Approach} — how things work
9. \section{Discussion} — implications, limitations
10. \section{Conclusion and Future Work}
11. \begin{thebibliography}{99} with \bibitem entries at the end

## Bibliography format
Include a \begin{thebibliography}{99} section at the end with all cited works.
Each entry: \bibitem{citation_key} Author, "Title," Journal/Conference, Year.
Include ALL used citation keys. Use the actual source metadata provided.

## Language
Technical, precise, formal academic tone. No fluff. Every sentence should carry information.

Return ONLY the raw LaTeX content. No markdown fences, no explanations."""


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

    return {
        "latex_content": latex,
        "status": "reviewing",
    }
