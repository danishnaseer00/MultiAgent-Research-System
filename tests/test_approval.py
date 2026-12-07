from app.agents.approval import approval_gate, route_after_approval
from app.state import ResearchState


def test_approval_gate_is_a_noop_when_disabled():
    result = approval_gate(ResearchState(topic="test"))

    assert result == {"human_approved": True}


def test_route_after_approval_continues_when_approved():
    state = ResearchState(topic="test", human_approved=True)
    assert route_after_approval(state) == "search"


def test_route_after_approval_stops_when_rejected():
    state = ResearchState(topic="test", human_approved=False)
    assert route_after_approval(state) == "end"


def test_route_after_approval_stops_without_a_decision():
    assert route_after_approval(ResearchState(topic="test")) == "end"
