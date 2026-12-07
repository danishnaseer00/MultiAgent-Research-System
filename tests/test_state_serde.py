from app.main import _checkpoint_serde
from app.state import (
    AgentResult,
    AgentReview,
    ClaimFinding,
    Handoff,
    ResearchState,
    ReviewIssue,
    Source,
)


def test_checkpoint_serde_round_trips_custom_state_types():
    serde = _checkpoint_serde()
    payload = {
        "state": ResearchState(
            topic="LoRA",
            sources=[Source(title="LoRA", citation_key="hu2021lora")],
            citation_review=AgentReview(
                score=90,
                issues=[ReviewIssue(problem="minor")],
            ),
            claims=[ClaimFinding(claim="test", status="supported")],
        ),
        "handoff": Handoff(to="writer", objective="revise"),
        "result": AgentResult(agent="writer", status="ok"),
    }

    type_name, data = serde.dumps_typed(payload)
    restored = serde.loads_typed((type_name, data))

    assert restored == payload
