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


def test_get_llm_with_search_uses_search_model(monkeypatch):
    """When LLM_SEARCH_MODEL is set, search uses it (faster model) instead of
    LLM_MODEL — keeps classification on the heavy model while speeding up
    search_web."""
    from agents.llm import get_llm_with_search
    from config import get_settings
    get_llm_with_search.cache_clear()
    get_settings.cache_clear()
    s = get_settings()
    monkeypatch.setattr(s, "llm_search_model", "qwen-plus", raising=False)
    try:
        llm = get_llm_with_search()
        assert llm.model_name == "qwen-plus"
    finally:
        get_llm_with_search.cache_clear()
        get_settings.cache_clear()


def test_get_llm_with_search_falls_back_to_llm_model(monkeypatch):
    """Empty LLM_SEARCH_MODEL falls back to LLM_MODEL."""
    from agents.llm import get_llm_with_search
    from config import get_settings
    get_llm_with_search.cache_clear()
    get_settings.cache_clear()
    s = get_settings()
    monkeypatch.setattr(s, "llm_search_model", "", raising=False)
    monkeypatch.setattr(s, "llm_model", "qwen3.6-max-preview", raising=False)
    try:
        llm = get_llm_with_search()
        assert llm.model_name == "qwen3.6-max-preview"
    finally:
        get_llm_with_search.cache_clear()
        get_settings.cache_clear()
