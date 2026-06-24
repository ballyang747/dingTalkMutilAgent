import pytest
from agents.dispatcher import Dispatcher


class FakeExec:
    async def search_web(self, **ctx):
        return f"search:{ctx.get('query')}"
    async def answer(self, **ctx):
        return "answered"


def make():
    execs = {"search": FakeExec(), "domain": FakeExec()}
    return Dispatcher(executors=execs)


def test_tool_map_has_search_web():
    assert "search_web" in Dispatcher.TOOL_MAP
    assert Dispatcher.TOOL_MAP["search_web"][0] == "search"


def test_uppercase_alias():
    d = make()
    assert d.has_tool("SEARCH_WEB") is True


def test_unknown_tool():
    assert make().has_tool("nope") is False


@pytest.mark.asyncio
async def test_dispatch_step_merges_args():
    d = make()
    step = type("S", (), {"tool": "search_web", "args": {"query": "天气"}})()
    r = await d.dispatch_step("search_web", {"user_input": "hi", "step": step})
    assert r == "search:天气"


def test_tool_map_has_memory_fact_tools():
    assert Dispatcher.TOOL_MAP["store_fact"] == ("memory", "store_fact")
    assert Dispatcher.TOOL_MAP["recall_facts"] == ("memory", "recall_facts")


def test_uppercase_fact_aliases():
    """Router emits uppercase action names; has_tool must accept them."""
    d = make()
    assert d.has_tool("STORE_FACT") is True
    assert d.has_tool("RECALL_FACTS") is True


def test_tool_map_has_wiki_ingest():
    assert Dispatcher.TOOL_MAP["wiki_ingest"] == ("wiki", "ingest")


def test_uppercase_wiki_ingest_alias():
    assert make().has_tool("WIKI_INGEST") is True


def test_tool_map_has_wiki_query():
    assert Dispatcher.TOOL_MAP["wiki_query"] == ("wiki", "query")


def test_tool_map_has_wiki_lint():
    assert Dispatcher.TOOL_MAP["wiki_lint"] == ("wiki", "lint")
