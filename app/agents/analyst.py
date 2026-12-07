from langchain_core.messages import HumanMessage, SystemMessage
from langchain_mistralai import ChatMistralAI

from app.config import settings
from app.json_utils import parse_llm_json
from app.state import AgentResult, ClaimFinding, ResearchState

ANALYST_PROMPT = r"""You are the claim analyst in a multi-agent research system. You do not rewrite the paper. You audit its factual claims against the provided sources and produce precise, source-grounded repair instructions for the writer.

## What to do
1. Read the paper and the review findings. Focus on claims the fact checker flagged.
2. For each claim, classify it as supported, unsupported, or overstated.
3. For supported claims, name the source key and the supporting evidence.
4. For unsupported or overstated claims, give a concrete fix: cite a specific source, soften the claim, or remove it.
5. Never invent sources, quotes, or evidence. Only use the source metadata provided.
6. Keep the findings focused: at most 12, highest impact first.

## Output format (ONLY valid JSON, no markdown)
{
  "findings": [
    {
      "claim": "The exact claim from the paper",
      "location": "Section 2, paragraph 3",
      "status": "supported|unsupported|overstated",
      "support": "citation_key plus the supporting evidence, or 'none'",
      "fix": "What the writer should change"
    }
  ],
  "summary": "One paragraph on the main claim-level problems and what to do."
}
"""


def _sources_text(state: ResearchState) -> str:
    blocks = []
    for source in state.sources:
        blocks.append(
            f"Key: {source.citation_key}\n"
            f"Title: {source.title}\n"
            f"Authors: {', '.join(source.authors)}\n"
            f"Year: {source.published_date[:4]}\n"
            f"Abstract: {source.content_snippet[:500]}"
        )
    return "\n\n".join(blocks) or "(no sources)"


def _review_task(state: ResearchState) -> str:
    parts = []
    if state.fact_review.feedback:
        parts.append(f"Fact checker: {state.fact_review.feedback}")
    for issue in state.fact_review.issues:
        parts.append(
            f"- [{issue.severity}] {issue.location}: {issue.problem} "
            f"(suggested fix: {issue.fix})"
        )
    if state.handoff and state.handoff.objective:
        parts.append(f"Supervisor objective: {state.handoff.objective}")
    return "\n".join(parts) or "No specific fact-check findings were supplied."


def _format_notes(findings: list[ClaimFinding], summary: str) -> str:
    lines = ["## Analyst findings"]
    if findings:
        for finding in findings[:12]:
            lines.append(
                f"- [{finding.status}] {finding.location}: {finding.claim}\n"
                f"  Support: {finding.support or 'none'}\n"
                f"  Fix: {finding.fix or 'revise or remove the claim'}"
            )
    else:
        lines.append("- No unsupported claims identified.")
    if summary:
        lines.append(f"\nSummary: {summary}")
    return "\n".join(lines)


def analyst_node(state: ResearchState) -> dict:
    """Verify flagged claims and produce repair notes for the writer."""
    if not state.latex_content.strip():
        return {
            "analyst_notes": "No paper to analyze.",
            "claims": [],
            "handoff": None,
            "agent_results": [
                AgentResult(agent="analyst", status="failed", error="empty paper")
            ],
            "agent_trace": [{
                "agent": "analyst",
                "event": "skipped",
                "detail": "empty paper",
            }],
        }

    error = ""
    status = "ok"
    try:
        llm = ChatMistralAI(
            model=settings.mistral_model,
            api_key=settings.mistral_api_key,
            temperature=0.0,
        )
        msg = llm.invoke([
            SystemMessage(content=ANALYST_PROMPT),
            HumanMessage(
                content=f"Topic: {state.topic}\n\n"
                        f"--- REVIEW FINDINGS ---\n{_review_task(state)}\n\n"
                        f"--- SOURCES ---\n{_sources_text(state)}\n\n"
                        f"--- PAPER ---\n{state.latex_content}"
            ),
        ])
        data = parse_llm_json(msg.content)

        findings: list[ClaimFinding] = []
        for item in data.get("findings", []):
            if not isinstance(item, dict):
                continue
            try:
                findings.append(ClaimFinding(**item))
            except Exception:
                continue
        summary = str(data.get("summary", ""))
    except Exception as exc:
        # The writer still receives the reviewer feedback, so degrade instead
        # of blocking the revision.
        findings = []
        summary = f"Analyst fallback: {type(exc).__name__}: {exc}"
        error = f"{type(exc).__name__}: {exc}"
        status = "partial"

    notes = _format_notes(findings, summary)

    return {
        "analyst_notes": notes,
        "claims": findings,
        "handoff": None,
        "agent_results": [
            AgentResult(
                agent="analyst",
                status=status,
                summary=f"{len(findings)} claims checked",
                error=error,
            )
        ],
        "agent_trace": [{
            "agent": "analyst",
            "event": "analyzed",
            "detail": f"{len(findings)} findings",
        }],
    }
