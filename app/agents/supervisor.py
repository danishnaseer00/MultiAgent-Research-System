from app.state import AgentResult, AgentReview, Handoff, ResearchState

_MAX_ISSUES = 5


def _issue_lines(review: AgentReview) -> list[str]:
    return [
        f"[{issue.severity}] {issue.location}: {issue.problem}"
        for issue in review.issues
    ][:_MAX_ISSUES]


def needs_source_repair(state: ResearchState) -> bool:
    """True when the review indicates the source pool itself is insufficient."""
    review = state.citation_review
    if review.error:
        return False

    for issue in review.issues:
        problem = issue.problem.lower()
        if "fabricated" in problem or "not in the provided source set" in problem:
            return True

    return len(state.sources) < 3 and state.review_score < 80


def needs_claim_analysis(state: ResearchState) -> bool:
    """True when claims are unsupported or misattributed, not just poorly written."""
    review = state.fact_review
    if review.error:
        return False
    if review.score < 70:
        return True
    return any(
        issue.severity.lower() in {"critical", "major"}
        for issue in review.issues
    )


def needs_writer_revision(state: ResearchState) -> bool:
    review = state.style_review
    if review.error:
        return False
    return review.score < 80 or any(
        issue.severity.lower() in {"critical", "major"}
        for issue in review.issues
    )


def _source_handoff(state: ResearchState) -> Handoff:
    reasons = _issue_lines(state.citation_review)
    if len(state.sources) < 3:
        reasons.append(f"Only {len(state.sources)} sources are available.")
    objective = (
        "Find additional or replacement sources that resolve these citation "
        "problems. Prefer primary papers and verify that each requested work "
        "actually exists. Do not fabricate sources.\n"
        + "\n".join(f"- {line}" for line in reasons)
    )
    return Handoff(
        to="searcher",
        objective=objective,
        reason="source_gap",
        context_refs=[f"source:{s.citation_key}" for s in state.sources if s.citation_key],
        done_when="Each flagged citation is either backed by a retrieved source or removed from the paper.",
    )


def _analyst_handoff(state: ResearchState) -> Handoff:
    reasons = _issue_lines(state.fact_review)
    if not reasons and state.fact_review.feedback:
        reasons.append(state.fact_review.feedback)
    objective = (
        "Verify the factual claims flagged by the review team against the "
        "available sources. For each claim, identify the supporting source or "
        "give a concrete fix. Do not invent evidence.\n"
        + "\n".join(f"- {line}" for line in reasons)
    )
    return Handoff(
        to="analyst",
        objective=objective,
        reason="claim_gap",
        context_refs=[issue.location for issue in state.fact_review.issues if issue.location],
        done_when="Every major factual claim is marked supported, overstated, or unsupported with a fix.",
    )


def _writer_handoff(state: ResearchState) -> Handoff:
    reasons = _issue_lines(state.style_review)
    if not reasons:
        reasons = _issue_lines(state.citation_review)
    if not reasons and state.review_feedback:
        reasons.append(state.review_feedback[:1000])
    objective = (
        "Revise the paper to address the review findings. Keep citations "
        "grounded in the provided sources and use any analyst notes.\n"
        + "\n".join(f"- {line}" for line in reasons)
    )
    return Handoff(
        to="writer",
        objective=objective,
        reason="prose_gap",
        context_refs=[issue.location for issue in state.review_issues if issue.location],
        done_when="The review findings are resolved and the paper still compiles.",
    )


def _decision(
    action: str,
    status: str,
    handoff: Handoff | None,
    reason: str,
    **updates,
) -> dict:
    return {
        "next_action": action,
        "status": status,
        "handoff": handoff,
        "agent_results": [
            AgentResult(
                agent="supervisor",
                status="ok",
                summary=f"route={action} reason={reason}",
            )
        ],
        "agent_trace": [{
            "agent": "supervisor",
            "event": "route",
            "detail": f"{action} ({reason})",
        }],
        **updates,
    }


def supervisor_node(state: ResearchState) -> dict:
    """Deterministic policy: accept, repair sources, analyze claims, or revise.

    The supervisor never writes, searches, or reviews. It only routes, enforces
    budgets, and records a typed handoff for the next specialist.
    """
    score = state.review_score

    if score >= 80 or state.revision_count >= state.max_revisions:
        accepted = score >= 80
        reason = "score" if accepted else "max_revisions"
        return _decision(
            "end",
            "accepted" if accepted else "max_revisions",
            None,
            reason,
        )

    if needs_source_repair(state) and state.search_round < state.max_search_rounds:
        return _decision(
            "searcher",
            "searching",
            _source_handoff(state),
            "source_gap",
            search_round=state.search_round + 1,
        )

    if needs_claim_analysis(state) and state.analyst_round < state.max_analyst_rounds:
        return _decision(
            "analyst",
            "analyzing",
            _analyst_handoff(state),
            "claim_gap",
            analyst_round=state.analyst_round + 1,
        )

    if needs_writer_revision(state) or state.revision_count < state.max_revisions:
        return _decision(
            "writer",
            "revising",
            _writer_handoff(state),
            "prose_gap",
        )

    return _decision("end", "max_revisions", None, "no_route")


def route_from_supervisor(state: ResearchState) -> str:
    """Map the supervisor's decision onto graph node keys."""
    return state.next_action or "end"
