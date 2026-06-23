from agents.structured_output import ReasonerOutput, PlannerOutput, PlanStepOutput


def test_reasoner_output():
    r = ReasonerOutput(action="SEARCH_WEB", intent="web_search", requires_planner=False, reasoning="x")
    assert r.action == "SEARCH_WEB"


def test_planner_output():
    s = PlanStepOutput(id="step_1", tool="search_web", args={"query": "q"}, depends_on=[], reason="r")
    p = PlannerOutput(intent="web_search", requires_confirmation=False, risk_level="low", steps=[s], reasoning="x")
    assert p.steps[0].tool == "search_web"


def test_get_llm_returns_chat():
    from agents.llm import get_llm
    llm = get_llm()
    assert llm is not None
