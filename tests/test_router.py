import pytest
from agents.router import Router
from agents.structured_output import ReasonerOutput


class FakeLLM:
    def __init__(self, payload):
        self.payload = payload
    def with_structured_output(self, schema):
        outer = self
        class _Bound:
            async def ainvoke(self, messages):
                return outer.payload
        return _Bound()


@pytest.mark.asyncio
async def test_structured_path():
    llm = FakeLLM(ReasonerOutput(action="SEARCH_WEB", intent="web_search"))
    r = await Router(llm=llm).classify("查天气", {})
    assert r.action == "SEARCH_WEB"


@pytest.mark.asyncio
async def test_fallback_to_answer_on_failure():
    class BadLLM:
        def with_structured_output(self, schema):
            class _Bound:
                async def ainvoke(self, messages):
                    raise RuntimeError("boom")
            return _Bound()
    r = await Router(llm=BadLLM()).classify("随便", {})
    assert r.action == "ANSWER"


def test_system_prompt_contains_json_keyword():
    """DashScope json_mode requires the literal word 'json' in the messages;
    without it the Router's structured-output call 400s and every message
    silently falls back to ANSWER (losing search/todo routing)."""
    from agents.router import SYSTEM_PROMPT
    assert "json" in SYSTEM_PROMPT.lower()
