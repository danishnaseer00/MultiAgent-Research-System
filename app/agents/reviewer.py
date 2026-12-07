import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_mistralai import ChatMistralAI
from langgraph.graph import END, START, StateGraph

from app.config import settings
from app.json_utils import parse_llm_json
from app.state import AgentResult, AgentReview, ResearchState, ReviewIssue

# ---------------------------------------------------------------------------
# Citation checker (deterministic — no LLM, no hallucination)
# ---------------------------------------------------------------------------

_CITE_RE = re.compile(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}")
_BIB_RE = re.compile(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}")


def _extract_keys(pattern: re.Pattern[str], latex: str) -> set[str]:
    keys: set[str] = set()
    for match in pattern.finditer(latex):
        for key in match.group(1).split(","):
            key = key.strip()
            if key:
                keys.add(key)
    return keys


def _source_keys(state: ResearchState) -> set[str]:
    keys: set[str] = set()
    for source in state.sources:
        key = source.get("citation_key", "") if isinstance(source, dict) else source.citation_key
        if key:
            keys.add(key)
    return keys


def citation_checker(state: ResearchState) -> dict:
    latex = state.latex_content or ""
    cited = _extract_keys(_CITE_RE, latex)
    bibbed = _extract_keys(_BIB_RE, latex)
    available = _source_keys(state)

    issues: list[ReviewIssue] = []
    missing_bib = sorted(cited - bibbed)
    fabricated = sorted(cited - available)
    uncited = sorted(bibbed - cited)

    for key in missing_bib:
        severity = "critical" if key in fabricated else "major"
        issues.append(ReviewIssue(
            severity=severity,
            location=f"\\cite{{{key}}}",
            problem=f"Citation key '{key}' has no matching \\bibitem.",
            fix="Add a \\bibitem for this key or remove the citation.",
        ))

    for key in fabricated:
        issues.append(ReviewIssue(
            severity="critical",
            location=f"\\cite{{{key}}}",
            problem=f"Citation key '{key}' is not in the provided source set (fabricated citation).",
            fix="Cite only sources supplied by the search agent.",
        ))

    for key in uncited:
        issues.append(ReviewIssue(
            severity="minor",
            location=f"\\bibitem{{{key}}}",
            problem=f"Bibliography entry '{key}' is never cited.",
            fix="Cite it in the text or remove it from the bibliography.",
        ))

    if not cited:
        issues.append(ReviewIssue(
            severity="major",
            location="Whole paper",
            problem="No \\cite{} commands found.",
            fix="Cite sources for factual claims and related work.",
        ))

    score = 100
    score -= 20 * len(missing_bib)
    score -= 25 * len(fabricated)
    score -= 5 * len(uncited)
    if not cited:
        score -= 30
    if not latex.strip():
        score = 0
    score = max(0, min(100, score))

    feedback = (
        f"Citation check: {len(cited)} cited keys, {len(bibbed)} bibliography entries, "
        f"{len(fabricated)} fabricated, {len(missing_bib)} missing bibitems, "
        f"{len(uncited)} uncited entries."
    )

    return {
        "citation_review": AgentReview(score=score, feedback=feedback, issues=issues),
        "agent_trace": [{
            "agent": "citation_checker",
            "event": "checked",
            "detail": f"score={score}",
        }],
    }


# ---------------------------------------------------------------------------
# Fact checker (LLM)
# ---------------------------------------------------------------------------

FACT_PROMPT = r"""You are the fact-check agent in a multi-agent review team. Check the paper's claims against the provided source abstracts.

## What to check
- Every factual claim must be supported by the cited source.
- Results, numbers, and attributions must match the source.
- Claims that are not covered by any source are unsupported.

## Scoring (0-100)
- 90-100: claims are accurate and well supported.
- 70-89: mostly accurate, minor overstatement.
- 40-69: several unsupported or misattributed claims.
- 0-39: pervasive fabrication or misattribution.

## Output format (ONLY valid JSON, no markdown)
{
  "score": 0-100,
  "feedback": "Specific written feedback referencing sections or claims.",
  "issues": [
    {
      "severity": "critical|major|minor",
      "location": "Section 2, paragraph 3",
      "problem": "Claim about X is not supported by the cited source.",
      "fix": "Cite a source that supports it, soften the claim, or remove it."
    }
  ]
}
"""

STYLE_PROMPT = r"""You are the style and LaTeX reviewer in a multi-agent review team. Check the paper's structure, writing, and LaTeX correctness.

## What to check
- Required sections: abstract, introduction, related work, method/background, discussion, conclusion.
- Academic tone, clarity, grammar.
- LaTeX syntax: balanced braces, valid environments, proper \cite and \bibitem usage.
- Overall completeness and coherence.

## Scoring (0-100)
- 90-100: publication-ready structure and writing.
- 70-89: solid, with minor issues.
- 40-69: missing sections or significant writing/LaTeX problems.
- 0-39: structurally broken or unreadable.

## Output format (ONLY valid JSON, no markdown)
{
  "score": 0-100,
  "feedback": "Specific written feedback.",
  "issues": [
    {
      "severity": "critical|major|minor",
      "location": "Section or LaTeX construct",
      "problem": "What is wrong.",
      "fix": "What to change."
    }
  ]
}
"""


def _coerce_score(value: Any) -> int:
    try:
        score = int(float(value))
    except (TypeError, ValueError):
        return 0
    return max(0, min(100, score))


def _run_llm_review(prompt: str, content: str) -> AgentReview:
    llm = ChatMistralAI(
        model=settings.mistral_model,
        api_key=settings.mistral_api_key,
        temperature=0.1,
    )
    msg = llm.invoke([
        SystemMessage(content=prompt),
        HumanMessage(content=content),
    ])
    data = parse_llm_json(msg.content)

    issues: list[ReviewIssue] = []
    for item in data.get("issues", []):
        if not isinstance(item, dict):
            continue
        try:
            issues.append(ReviewIssue(**item))
        except Exception:
            continue

    return AgentReview(
        score=_coerce_score(data.get("score", 0)),
        feedback=str(data.get("feedback", "")),
        issues=issues,
    )


def _sources_text(state: ResearchState) -> str:
    blocks = []
    for source in state.sources:
        if isinstance(source, dict):
            blocks.append(
                f"Key: {source.get('citation_key', '')}\n"
                f"Title: {source.get('title', '')}\n"
                f"Authors: {', '.join(source.get('authors', []))}\n"
                f"Year: {str(source.get('published_date', ''))[:4]}\n"
                f"Abstract: {str(source.get('content_snippet', ''))[:400]}"
            )
        else:
            blocks.append(
                f"Key: {source.citation_key}\n"
                f"Title: {source.title}\n"
                f"Authors: {', '.join(source.authors)}\n"
                f"Year: {source.published_date[:4]}\n"
                f"Abstract: {source.content_snippet[:400]}"
            )
    return "\n\n".join(blocks)


def fact_checker(state: ResearchState) -> dict:
    if not state.latex_content.strip():
        return {
            "fact_review": AgentReview(
                score=0,
                feedback="No paper to fact-check.",
                error="empty paper",
            ),
            "agent_trace": [{
                "agent": "fact_checker",
                "event": "skipped",
                "detail": "empty paper",
            }],
        }

    try:
        review = _run_llm_review(
            FACT_PROMPT,
            f"Topic: {state.topic}\n\n"
            f"--- SOURCES ---\n{_sources_text(state)}\n\n"
            f"--- PAPER ---\n{state.latex_content}",
        )
    except Exception as exc:
        review = AgentReview(
            score=0,
            feedback="Fact checker failed.",
            error=f"{type(exc).__name__}: {exc}",
        )

    return {
        "fact_review": review,
        "agent_trace": [{
            "agent": "fact_checker",
            "event": "checked",
            "detail": f"score={review.score}" if not review.error else review.error,
        }],
    }


def style_checker(state: ResearchState) -> dict:
    if not state.latex_content.strip():
        return {
            "style_review": AgentReview(
                score=0,
                feedback="No paper to review.",
                error="empty paper",
            ),
            "agent_trace": [{
                "agent": "style_checker",
                "event": "skipped",
                "detail": "empty paper",
            }],
        }

    try:
        review = _run_llm_review(
            STYLE_PROMPT,
            f"Topic: {state.topic}\n\n--- PAPER ---\n{state.latex_content}",
        )
    except Exception as exc:
        review = AgentReview(
            score=0,
            feedback="Style checker failed.",
            error=f"{type(exc).__name__}: {exc}",
        )

    return {
        "style_review": review,
        "agent_trace": [{
            "agent": "style_checker",
            "event": "checked",
            "detail": f"score={review.score}" if not review.error else review.error,
        }],
    }


# ---------------------------------------------------------------------------
# Aggregator
# ---------------------------------------------------------------------------

WEIGHTS = {"citation": 0.40, "fact": 0.25, "style": 0.35}


def _as_review(value: Any) -> AgentReview:
    if isinstance(value, AgentReview):
        return value
    if isinstance(value, dict):
        try:
            return AgentReview(**value)
        except Exception:
            return AgentReview(error="invalid review payload")
    return AgentReview(error="missing review")


def aggregate_reviews(state: ResearchState) -> dict:
    reviews = {
        "citation": _as_review(state.citation_review),
        "fact": _as_review(state.fact_review),
        "style": _as_review(state.style_review),
    }

    available = {name: review for name, review in reviews.items() if not review.error}
    if available:
        total_weight = sum(WEIGHTS[name] for name in available)
        score = round(
            sum(review.score * WEIGHTS[name] for name, review in available.items())
            / total_weight
        )
    else:
        score = 0

    issues: list[ReviewIssue] = []
    for name, review in reviews.items():
        for issue in review.issues:
            issues.append(issue.model_copy(update={
                "location": f"[{name}] {issue.location}".strip(),
            }))

    severity_rank = {"critical": 0, "major": 1, "minor": 2}
    issues.sort(key=lambda item: severity_rank.get(item.severity.lower(), 3))

    feedback_parts = []
    for name in ("citation", "fact", "style"):
        review = reviews[name]
        if review.error:
            feedback_parts.append(f"{name.title()} checker error: {review.error}")
        elif review.feedback:
            feedback_parts.append(f"{name.title()} ({review.score}/100): {review.feedback}")

    return {
        "review_score": score,
        "review_feedback": "\n\n".join(feedback_parts),
        "review_issues": issues,
        "review_dimensions": {name: review.score for name, review in reviews.items()},
        "revision_count": state.revision_count + 1,
        "status": "accepted" if score >= 80 else "revising",
        "agent_trace": [{
            "agent": "review_aggregator",
            "event": "scored",
            "detail": f"{score}/100",
        }],
    }


def build_review_team():
    builder = StateGraph(ResearchState)

    builder.add_node("citation_checker", citation_checker)
    builder.add_node("fact_checker", fact_checker)
    builder.add_node("style_checker", style_checker)
    builder.add_node("aggregate", aggregate_reviews)

    # Three specialists run in parallel; the aggregator fans them in.
    builder.add_edge(START, "citation_checker")
    builder.add_edge(START, "fact_checker")
    builder.add_edge(START, "style_checker")
    builder.add_edge(
        ["citation_checker", "fact_checker", "style_checker"],
        "aggregate",
    )
    builder.add_edge("aggregate", END)

    return builder.compile()


_review_team = build_review_team()


def reviewer_node(state: ResearchState) -> dict:
    """Top-level node wrapper: run the parallel review team subgraph.

    Returns only review-owned fields plus the trace entries added by this run.
    """
    trace_start = len(state.agent_trace)
    result = _review_team.invoke(state)

    keys = (
        "review_score",
        "review_feedback",
        "review_issues",
        "review_dimensions",
        "citation_review",
        "fact_review",
        "style_review",
        "revision_count",
        "status",
    )
    update = {key: result[key] for key in keys if key in result}
    update["agent_trace"] = result.get("agent_trace", [])[trace_start:]

    reviews = [
        _as_review(update.get(name))
        for name in ("citation_review", "fact_review", "style_review")
    ]
    errors = [review.error for review in reviews if review.error]
    update["agent_results"] = [
        AgentResult(
            agent="review_team",
            status="partial" if errors else "ok",
            summary=(
                f"score={update.get('review_score', 0)}, "
                f"dimensions={update.get('review_dimensions', {})}"
            ),
            error="; ".join(errors)[:300],
        )
    ]
    return update
