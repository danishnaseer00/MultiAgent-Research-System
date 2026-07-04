import json
from langchain_mistralai import ChatMistralAI
from langchain_core.messages import SystemMessage, HumanMessage
from app.config import settings
from app.state import ResearchState

REVIEWER_PROMPT = r"""You are a rigorous academic peer reviewer. Your job is to fact-check a generated LaTeX paper against its source materials and score it.

## Scoring criteria (0-100)
- **Citation accuracy (40 pts)**: Every \cite{} must reference a valid source key. No fabricated citations. Every factual claim must have a citation.
- **Source fidelity (25 pts)**: Claims must accurately represent what the source says. No hallucinated results or misattributed findings.
- **Structure & completeness (15 pts)**: Paper has all required sections (abstract, intro, related work, method, discussion, conclusion).
- **Writing quality (10 pts)**: Clear, precise, academic tone. No grammatical errors.
- **LaTeX correctness (10 pts)**: Valid LaTeX syntax, proper \cite{} usage, no unmatched braces.

## For each issue found, report:
1. The exact claim or citation in the paper
2. Why it's wrong (missing citation, fabricated claim, misattribution, etc.)
3. Severity: critical / major / minor
4. Suggested fix

## Output format (ONLY valid JSON, no markdown)
{
  "score": 0-100,
  "feedback": "Detailed written feedback for the author. Be specific. Reference line numbers or sections.",
  "issues": [
    {
      "severity": "critical",
      "location": "Section 2, paragraph 3",
      "problem": "Claim about X is not supported by any citation",
      "fix": "Add \cite{source_key} or remove claim"
    }
  ]
}
"""


def reviewer_node(state: ResearchState) -> dict:
    sources_text = "\n\n".join(
        f"Key: {s.citation_key}\n"
        f"Title: {s.title}\n"
        f"Authors: {', '.join(s.authors)}\n"
        f"Year: {s.published_date[:4]}\n"
        f"Abstract: {s.content_snippet[:400]}"
        for s in state.sources
    )

    llm = ChatMistralAI(
        model=settings.mistral_model,
        api_key=settings.mistral_api_key,
        temperature=0.1,
    )

    msg = llm.invoke([
        SystemMessage(content=REVIEWER_PROMPT),
        HumanMessage(content=f"Topic: {state.topic}\n\n"
                             f"--- SOURCES ---\n{sources_text}\n\n"
                             f"--- PAPER ---\n{state.latex_content}"),
    ])

    content = msg.content.strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[-1]
        content = content.rsplit("\n", 1)[0]
        if content.endswith("```"):
            content = content[:-3]
        if content.startswith("json"):
            content = content[4:].strip()

    review = json.loads(content)

    return {
        "review_score": review["score"],
        "review_feedback": review["feedback"],
        "revision_count": state.revision_count + 1,
        "status": "accepted" if review["score"] >= 80 else "revising",
    }
