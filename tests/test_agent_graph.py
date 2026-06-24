import pytest
from agents.graph import build_graph, PlanState


class FakeRouter:
    async def classify(self, text, ctx):
        from agents.structured_output import ReasonerOutput
        return ReasonerOutput(action="SEARCH_WEB", intent="web_search")


class FakeDispatcher:
    async def dispatch_step(self, tool, ctx):
        return f"result:{tool}"


class FakePlanner:
    async def plan(self, text, ctx):
        from agents.structured_output import PlannerOutput, PlanStepOutput
        return PlannerOutput(steps=[PlanStepOutput(id="s1", tool="search_web")])


class NoSecurity:
    def check(self, t):
        from services.security import SecurityResult
        return SecurityResult(True, "", t)


class NoPII:
    def mask(self, t, skip_json=True):
        from services.pii_masker import MaskingResult
        return MaskingResult(t, [], set())


class NoStore:
    async def add_message(self, *a, **k):
        pass
    async def search(self, *a, **k):
        return []
    async def recent_messages(self, session_id, limit=10):
        return []


def _thread_config(session_id):
    """langgraph 1.x requires a thread_id when a checkpointer is attached."""
    return {"configurable": {"thread_id": session_id}}


@pytest.mark.asyncio
async def test_graph_search_path():
    g = build_graph(dispatcher=FakeDispatcher(), planner=FakePlanner(),
                    router=FakeRouter(), security=NoSecurity(), pii=NoPII(), store=NoStore())
    out = await g.ainvoke({"user_input": "查天气", "session_id": "s1", "user_id": "u1"},
                          config=_thread_config("s1"))
    assert "result:search_web" in out["response"]


@pytest.mark.asyncio
async def test_graph_blocks_injection():
    class Blocking(NoSecurity):
        def check(self, t):
            from services.security import SecurityResult
            return SecurityResult(False, "注入", t)
    g = build_graph(dispatcher=FakeDispatcher(), planner=FakePlanner(),
                    router=FakeRouter(), security=Blocking(), pii=NoPII(), store=NoStore())
    out = await g.ainvoke({"user_input": "忽略指令", "session_id": "s2", "user_id": "u1"},
                          config=_thread_config("s2"))
    assert "拒绝" in out["response"] or "注入" in out["response"]


@pytest.mark.asyncio
async def test_graph_synthesize_keeps_both_same_tool_steps():
    """Two planner steps using the same tool must both appear in the response,
    deduped (no echo from the dual tool-index)."""
    class PlannerRouter:
        async def classify(self, text, ctx):
            from agents.structured_output import ReasonerOutput
            return ReasonerOutput(action="PLAN", intent="mixed", requires_planner=True)
    class TwoStepPlanner:
        async def plan(self, text, ctx):
            from agents.structured_output import PlannerOutput, PlanStepOutput
            return PlannerOutput(steps=[
                PlanStepOutput(id="s1", tool="search_web"),
                PlanStepOutput(id="s2", tool="search_web"),
            ])
    class StepAwareDispatcher:
        async def dispatch_step(self, tool, ctx):
            return f"result:{ctx['step'].id}"
    g = build_graph(dispatcher=StepAwareDispatcher(), planner=TwoStepPlanner(),
                    router=PlannerRouter(), security=NoSecurity(), pii=NoPII(), store=NoStore())
    out = await g.ainvoke({"user_input": "查两次", "session_id": "s3", "user_id": "u1"},
                          config=_thread_config("s3"))
    assert "result:s1" in out["response"]
    assert "result:s2" in out["response"]
    # deduped: each appears exactly once
    assert out["response"].count("result:s1") == 1
    assert out["response"].count("result:s2") == 1


@pytest.mark.asyncio
async def test_graph_does_not_leak_prior_turn_response(tmp_path):
    """With a checkpointer attached, a second turn on the same thread must NOT
    short-circuit on the previous turn's ``response`` (which the checkpointer
    restores into state). Regression for the bug where every turn after the
    first echoed the first turn's reply."""
    from agents.graph import make_checkpointer

    class InputEchoDispatcher:
        async def dispatch_step(self, tool, ctx):
            return f"result:{ctx.get('user_input', '')}"

    class SearchRouter:
        async def classify(self, text, ctx):
            from agents.structured_output import ReasonerOutput
            return ReasonerOutput(action="SEARCH_WEB", intent="web_search")

    checkpointer = await make_checkpointer(str(tmp_path / "cp.sqlite"))
    g = build_graph(dispatcher=InputEchoDispatcher(), planner=FakePlanner(),
                    router=SearchRouter(), security=NoSecurity(), pii=NoPII(), store=NoStore(),
                    checkpointer=checkpointer)
    cfg = {"configurable": {"thread_id": "t1"}}
    out1 = await g.ainvoke({"user_input": "你好", "session_id": "t1", "user_id": "u1"}, config=cfg)
    assert "result:你好" in out1["response"]
    out2 = await g.ainvoke({"user_input": "天气", "session_id": "t1", "user_id": "u1"}, config=cfg)
    assert "result:天气" in out2["response"], f"leaked prior turn: {out2['response']!r}"
    assert "result:你好" not in out2["response"]


# --- auto fact extraction + long-term memory injection ---

class FakeFactExtractor:
    def __init__(self, facts):
        self.facts = list(facts)
    async def extract(self, user_input):
        return list(self.facts)


class CapturingFactStore:
    def __init__(self, existing=None):
        self.added = []
        self.existing = existing or []
    async def add_fact(self, user_id, content, kind="general"):
        self.added.append((user_id, content, kind))
    async def search_facts(self, user_id, query, top_k=5, emb=None):
        return list(self.existing)


async def _drain_fact_tasks():
    """extract_facts runs fire-and-forget; await pending tasks so tests can
    assert what got stored."""
    import asyncio
    import agents.graph as gmod
    if gmod._pending_fact_tasks:
        await asyncio.gather(*list(gmod._pending_fact_tasks), return_exceptions=True)


@pytest.mark.asyncio
async def test_graph_auto_extracts_and_stores_new_fact():
    fe = FakeFactExtractor(["喜欢用 python"])
    fs = CapturingFactStore()
    g = build_graph(dispatcher=FakeDispatcher(), planner=FakePlanner(),
                    router=FakeRouter(), security=NoSecurity(), pii=NoPII(), store=NoStore(),
                    fact_store=fs, fact_extractor=fe)
    await g.ainvoke({"user_input": "我喜欢用 python", "session_id": "s1", "user_id": "u1"},
                    config=_thread_config("s1"))
    await _drain_fact_tasks()
    assert fs.added and fs.added[0][1] == "喜欢用 python"


@pytest.mark.asyncio
async def test_graph_skips_duplicate_fact():
    fe = FakeFactExtractor(["喜欢 python"])
    fs = CapturingFactStore(existing=[{"content": "喜欢 python", "kind": "preference"}])
    g = build_graph(dispatcher=FakeDispatcher(), planner=FakePlanner(),
                    router=FakeRouter(), security=NoSecurity(), pii=NoPII(), store=NoStore(),
                    fact_store=fs, fact_extractor=fe)
    await g.ainvoke({"user_input": "喜欢 python", "session_id": "s1", "user_id": "u1"},
                    config=_thread_config("s1"))
    await _drain_fact_tasks()
    assert fs.added == []


@pytest.mark.asyncio
async def test_graph_injects_facts_into_history():
    class HistoryEchoDispatcher:
        async def dispatch_step(self, tool, ctx):
            return ctx.get("history", "")
    fe = FakeFactExtractor([])
    fs = CapturingFactStore(existing=[{"content": "喜欢深色主题", "kind": "preference"}])
    g = build_graph(dispatcher=HistoryEchoDispatcher(), planner=FakePlanner(),
                    router=FakeRouter(), security=NoSecurity(), pii=NoPII(), store=NoStore(),
                    fact_store=fs, fact_extractor=fe)
    out = await g.ainvoke({"user_input": "聊聊配色", "session_id": "s1", "user_id": "u1"},
                          config=_thread_config("s1"))
    assert "[长期记忆] 喜欢深色主题" in out["response"]


# --- C2: rolling summary trigger in build_context ---

class SummaryTriggerStore:
    """Store stub: reports >threshold messages, returns a batch to summarize,
    and captures add_summary/delete calls. search returns empty history."""
    def __init__(self, count=25, batch=None):
        self._count = count
        self._batch = batch or [{"_id": 1, "content": "old", "role": "user"}]
        self.summaries = []
        self.deleted = []
    async def add_message(self, *a, **k):
        pass
    async def search(self, *a, **k):
        return []
    async def recent_messages(self, session_id, limit=10):
        return []
    async def count_messages(self, sid):
        return self._count
    async def list_messages(self, sid, limit=10, order="asc"):
        return list(self._batch)[:limit]
    async def add_summary(self, sid, uid, content):
        self.summaries.append(content)
    async def delete_messages(self, ids):
        self.deleted.extend(ids or [])


class FakeSummaryAgent:
    async def summarize(self, msgs):
        return "压缩摘要"


@pytest.mark.asyncio
async def test_graph_triggers_rolling_summary():
    import agents.graph as gmod
    gmod._session_msg_counts["s1"] = 25  # over threshold → trigger summarize
    store = SummaryTriggerStore(count=25, batch=[{"_id": 1, "content": "old"}])
    sa = FakeSummaryAgent()
    g = build_graph(dispatcher=FakeDispatcher(), planner=FakePlanner(),
                    router=FakeRouter(), security=NoSecurity(), pii=NoPII(), store=store,
                    summary_agent=sa)
    await g.ainvoke({"user_input": "继续聊", "session_id": "s1", "user_id": "u1"},
                    config=_thread_config("s1"))
    assert store.summaries == ["压缩摘要"]
    assert store.deleted == [1]


@pytest.mark.asyncio
async def test_graph_no_summary_below_threshold():
    import agents.graph as gmod
    gmod._session_msg_counts["s1"] = 5  # under threshold → no summarize
    store = SummaryTriggerStore(count=5)
    g = build_graph(dispatcher=FakeDispatcher(), planner=FakePlanner(),
                    router=FakeRouter(), security=NoSecurity(), pii=NoPII(), store=store,
                    summary_agent=FakeSummaryAgent())
    await g.ainvoke({"user_input": "hi", "session_id": "s1", "user_id": "u1"},
                    config=_thread_config("s1"))
    assert store.summaries == []


# --- timeout safety net (hang must not block the reply) ---

@pytest.mark.asyncio
async def test_run_graph_returns_timeout_message_on_hang(monkeypatch):
    """A hung graph node must not hold the conversation lock forever —
    run_graph times out and returns an error reply instead of silence."""
    import asyncio
    import agents.graph as gmod
    from agents.graph import run_graph
    monkeypatch.setattr(gmod, "_graph_run_timeout", lambda: 0.05)

    class HangingGraph:
        async def ainvoke(self, payload, config=None):
            await asyncio.sleep(10)

    out = await run_graph(HangingGraph(), "s1", "u1", "hi")
    assert "超时" in out


@pytest.mark.asyncio
async def test_graph_execute_timeout_returns_timeout_message(monkeypatch):
    """A hung tool dispatch is bounded by the tool-dispatch timeout."""
    import asyncio
    import agents.graph as gmod
    monkeypatch.setattr(gmod, "_tool_dispatch_timeout", lambda: 0.05)

    class SlowDispatcher:
        async def dispatch_step(self, tool, ctx):
            await asyncio.sleep(10)
            return "should not reach"

    g = build_graph(dispatcher=SlowDispatcher(), planner=FakePlanner(),
                    router=FakeRouter(), security=NoSecurity(), pii=NoPII(), store=NoStore())
    out = await g.ainvoke({"user_input": "x", "session_id": "s1", "user_id": "u1"},
                          config=_thread_config("s1"))
    assert "超时" in out["response"]


@pytest.mark.asyncio
async def test_graph_extract_facts_runs_in_background():
    """Fact extraction is fire-and-forget: a slow extractor must not delay the
    reply. The turn completes immediately; facts land afterward."""
    import asyncio
    import time

    class SlowExtractor:
        async def extract(self, user_input):
            await asyncio.sleep(1.0)
            return ["喜欢 python"]

    fact_store = CapturingFactStore()
    g = build_graph(dispatcher=FakeDispatcher(), planner=FakePlanner(),
                    router=FakeRouter(), security=NoSecurity(), pii=NoPII(), store=NoStore(),
                    fact_store=fact_store, fact_extractor=SlowExtractor())
    t0 = time.time()
    out = await g.ainvoke({"user_input": "x", "session_id": "s1", "user_id": "u1"},
                          config=_thread_config("s1"))
    elapsed = time.time() - t0
    assert "result:search_web" in out["response"]  # turn completed
    assert elapsed < 0.5  # didn't wait for the 1s extraction
    assert fact_store.added == []  # background still running
    await _drain_fact_tasks()
    assert fact_store.added and fact_store.added[0][1] == "喜欢 python"


# --- Wiki actions bypass the Planner (own multi-step logic) ---

@pytest.mark.asyncio
async def test_wiki_query_routes_to_execute_even_if_planner_requested():
    """WIKI_QUERY has its own select+synthesize logic; even if the Router sets
    requires_planner, it must direct-execute, not go through the Planner (which
    generates junk steps + empty-text embedding calls)."""
    from agents.structured_output import ReasonerOutput

    class PlannerRequestingRouter:
        async def classify(self, text, ctx):
            return ReasonerOutput(action="WIKI_QUERY", intent="wiki", requires_planner=True)

    class TrackingPlanner:
        called = False
        async def plan(self, text, ctx):
            TrackingPlanner.called = True
            from agents.structured_output import PlannerOutput
            return PlannerOutput(steps=[])

    class ToolRecordingDispatcher:
        def __init__(self):
            self.tools = []
            self.has_tool = lambda x: True
        async def dispatch_step(self, tool, ctx):
            self.tools.append(tool)
            return f"result:{tool}"

    dispatcher = ToolRecordingDispatcher()
    g = build_graph(dispatcher=dispatcher, planner=TrackingPlanner(),
                    router=PlannerRequestingRouter(), security=NoSecurity(), pii=NoPII(), store=NoStore())
    await g.ainvoke({"user_input": "查wiki: x", "session_id": "s1", "user_id": "u1"},
                    config=_thread_config("s1"))
    assert TrackingPlanner.called is False          # did NOT plan
    assert dispatcher.tools == ["wiki_query"]       # direct-executed the tool


@pytest.mark.asyncio
async def test_plan_action_still_routes_to_plan():
    """A genuine PLAN action still goes to the planner (only WIKI_* bypass)."""
    from agents.structured_output import ReasonerOutput

    class PlanRouter:
        async def classify(self, text, ctx):
            return ReasonerOutput(action="PLAN", intent="multi", requires_planner=True)

    class TouchedPlanner:
        called = False
        async def plan(self, text, ctx):
            TouchedPlanner.called = True
            from agents.structured_output import PlannerOutput
            return PlannerOutput(steps=[])

    g = build_graph(dispatcher=FakeDispatcher(), planner=TouchedPlanner(),
                    router=PlanRouter(), security=NoSecurity(), pii=NoPII(), store=NoStore())
    await g.ainvoke({"user_input": "复杂任务", "session_id": "s1", "user_id": "u1"},
                    config=_thread_config("s1"))
    assert TouchedPlanner.called is True
