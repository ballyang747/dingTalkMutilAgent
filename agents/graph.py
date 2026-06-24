import asyncio
import logging
import time
from typing import TypedDict

from langgraph.graph import StateGraph, END

from agents.memory import format_history, format_facts, is_duplicate_fact

logger = logging.getLogger(__name__)


def _llm_timeout() -> float:
    """Per-LLM-call timeout (seconds). A hung provider can't block the reply
    longer than this. Read from settings so it's tunable without code changes.
    """
    try:
        from config import get_settings
        return float(get_settings().llm_call_timeout_seconds)
    except Exception:
        return 30.0


def _recall_timeout() -> float:
    """Per-recall-op timeout (embedding call / Milvus search / summarize) in
    build_context. Kept smaller than the LLM timeout so a slow DashScope
    embedding can't blow the whole turn budget — recall degrades to empty
    instead of hanging the reply.
    """
    try:
        from config import get_settings
        return float(get_settings().memory_recall_timeout_seconds)
    except Exception:
        return 10.0


# Background fact-extraction tasks, tracked so tests can await them.
_pending_fact_tasks: set = set()

# In-memory per-session message counter, so build_context can decide whether
# to trigger rolling summary WITHOUT running the (slow) count_messages Milvus
# query every turn. Resets on restart; that just means summarize won't fire
# until `threshold` more messages accumulate after a restart — acceptable for
# a best-effort compression.
_session_msg_counts: dict[str, int] = {}


def _tool_dispatch_timeout() -> float:
    """Timeout for execute's tool dispatch (e.g. search_web). Web search +
    synthesis is legitimately slower than a classification call, so it gets
    its own (longer) budget — distinct from llm_call_timeout_seconds."""
    try:
        from config import get_settings
        return float(get_settings().tool_dispatch_timeout_seconds)
    except Exception:
        return 40.0


async def _safe_extract_facts(fact_extractor, fact_store, user_id, user_input):
    """Background fact extraction — best-effort, never raises to the caller.

    Runs out-of-band so the per-turn LLM cost of mem0-style extraction
    (~10s on a slow provider) doesn't block the reply. Facts surface on
    subsequent turns, not this one.
    """
    try:
        for fact in await fact_extractor.extract(user_input):
            existing = await fact_store.search_facts(user_id, fact, top_k=3)
            if is_duplicate_fact(fact, existing):
                continue
            await fact_store.add_fact(user_id, fact)
    except Exception as e:
        logger.warning("auto fact extract failed: %s", e)


class PlanState(TypedDict, total=False):
    user_input: str
    session_id: str
    user_id: str
    masked_input: str
    context: dict
    action: str
    results: dict
    response: str


def build_graph(dispatcher, planner, router, security, pii, store, checkpointer=None,
                fact_store=None, fact_extractor=None, summary_agent=None, embedding=None):
    g = StateGraph(PlanState)

    async def security_filter(state):
        # Reset per-turn transient fields. With a checkpointer attached, the
        # previous turn's `response`/`action`/`results`/`context` are restored
        # into state at the start of this invocation; the downstream nodes'
        # `if state.get("response"): return {}` short-circuits would otherwise
        # echo the old reply forever. Clearing them here makes each turn run
        # from a clean slate (multi-turn memory comes from Milvus, not the
        # checkpoint).
        reset = {"response": None, "masked_input": None, "action": None,
                 "results": None, "context": None}
        r = security.check(state.get("user_input", ""))
        if not r.passed:
            return {**reset, "response": f"消息被拒绝: {r.reason}"}
        return {**reset, "user_input": r.cleaned}

    async def pii_mask_input(state):
        if "response" in state and state.get("response"):
            return {}
        m = pii.mask(state.get("user_input", ""))
        return {"masked_input": m.masked_text}

    async def store_user_msg(state):
        if state.get("masked_input"):
            try:
                await store.add_message(state["session_id"], state.get("user_id", ""), "user", state["masked_input"])
            except Exception as e:
                logger.warning("store user msg failed: %s", e)
        return {}

    async def extract_facts(state):
        # Schedule fact extraction as a BACKGROUND task so its ~10s LLM call
        # doesn't block the reply. Facts are for future turns, not this one.
        # Tracked in _pending_fact_tasks so tests can await completion.
        if not fact_store or not fact_extractor:
            return {}
        user_input = state.get("masked_input", state.get("user_input", ""))
        user_id = state.get("user_id", "")
        if not user_input or not user_id:
            return {}
        task = asyncio.create_task(_safe_extract_facts(fact_extractor, fact_store, user_id, user_input))
        _pending_fact_tasks.add(task)
        task.add_done_callback(_pending_fact_tasks.discard)
        return {}

    async def build_context(state):
        t0 = time.time()
        from config import get_settings
        s = get_settings()
        ctx = {"user_input": state.get("masked_input", state.get("user_input", "")),
               "session_id": state.get("session_id", ""), "user_id": state.get("user_id", "")}
        rt = _recall_timeout()

        async def _bounded(coro, label):
            try:
                return await asyncio.wait_for(coro, timeout=rt)
            except asyncio.TimeoutError:
                logger.warning("%s timed out after %ss — skipping", label, rt)
                return None
            except Exception as e:
                logger.warning("%s failed: %s", label, e)
                return None

        # Rolling summary: if this session is long, compress the oldest batch
        # into a summary before recall so history stays compact. Use the
        # in-memory counter to decide — avoids the slow count_messages Milvus
        # query every turn (was 10s/turn). Only when the counter crosses the
        # threshold do we do the (still bounded) summarize work.
        if summary_agent:
            try:
                from agents.summary_agent import maybe_summarize
                if s.memory_summarize_enabled:
                    sid = ctx["session_id"]
                    _session_msg_counts[sid] = _session_msg_counts.get(sid, 0) + 1
                    count = _session_msg_counts[sid]
                    if count > s.memory_summarize_threshold:
                        summarized = await _bounded(
                            maybe_summarize(store, sid, ctx["user_id"], summary_agent,
                                            threshold=s.memory_summarize_threshold,
                                            batch=s.memory_summarize_batch, count=count),
                            "summarize")
                        if summarized:
                            _session_msg_counts[sid] = max(0, count - s.memory_summarize_batch)
            except Exception as e:
                logger.warning("summarize trigger failed: %s", e)

        # Compute the query embedding ONCE and reuse for both recalls — two
        # DashScope embedding calls per turn was the main build_context cost.
        q_emb = None
        if embedding is not None:
            q_emb = await _bounded(embedding.embed(ctx["user_input"]), "query embedding")

        history_parts = []
        # Multi-turn continuity: fetch the recent N messages in chronological
        # order. Vector search returns semantically-similar messages (wrong
        # tool for history — "summarize our chat" needs the actual recent
        # turns, not messages similar to the latest one).
        recent = await _bounded(
            store.recent_messages(ctx["session_id"], limit=s.conversation_history_limit),
            "conversation recall")
        if recent:
            history_parts.append(format_history(recent))
        # Inject long-term user facts relevant to this turn so the LLM can use
        # them without an explicit "what do you remember" prompt.
        if fact_store:
            facts = await _bounded(fact_store.search_facts(ctx["user_id"], ctx["user_input"], top_k=3, emb=q_emb),
                                   "fact recall")
            if facts:
                history_parts.append(format_facts(facts))
        ctx["history"] = "\n".join(p for p in history_parts if p)
        logger.info("build_context done in %.2fs", time.time() - t0)
        return {"context": ctx}

    async def reason(state):
        if state.get("response"):
            return {}
        t0 = time.time()
        r = await router.classify(state["context"]["user_input"], state["context"])
        logger.info("reason(%s) done in %.2fs", r.action, time.time() - t0)
        return {"action": r.action, "context": {**state["context"], "action": r.action, "requires_planner": r.requires_planner}}

    def route_decision(state):
        if state.get("response"):
            return "synthesize"
        action = state.get("action", "ANSWER")
        if action == "PLAN" or state["context"].get("requires_planner"):
            # Wiki actions carry their own multi-step LLM logic (ingest/query/
            # lint) and must NOT go through the Planner — the Planner generates
            # junk steps (writes, empty-text embedding calls) for them.
            if action in ("WIKI_INGEST", "WIKI_QUERY", "WIKI_LINT"):
                return "execute"
            return "plan"
        return "execute"

    async def execute(state):
        if state.get("response"):
            return {}
        action = state.get("action", "ANSWER").lower()
        # guardrail: FakeDispatcher-style mocks may not implement has_tool; default to True
        has_tool = getattr(dispatcher, "has_tool", None)
        if has_tool is None:
            tool = action
        else:
            tool = action if has_tool(action) else "answer"
        t0 = time.time()
        tdt = _tool_dispatch_timeout()
        try:
            res = await asyncio.wait_for(dispatcher.dispatch_step(tool, state["context"]),
                                         timeout=tdt)
        except asyncio.TimeoutError:
            logger.warning("dispatch %s timed out after %ss", tool, tdt)
            res = "[工具调用超时]"
        except Exception as e:
            logger.warning("dispatch %s failed: %s", tool, e)
            res = f"[工具调用失败: {e}]"
        logger.info("execute(%s) done in %.2fs", tool, time.time() - t0)
        # guardrail: truncate oversized tool output
        from config import get_settings
        max_len = get_settings().tool_output_max_length
        if isinstance(res, str) and len(res) > max_len:
            res = res[:max_len] + "...[截断]"
        return {"results": {tool: res}, "context": {**state["context"], "last_result": res}}

    async def plan(state):
        if state.get("response"):
            return {}
        p = await planner.plan(state["context"]["user_input"], state["context"])
        results = await _run_plan(p, state["context"], dispatcher)
        return {"results": results, "context": {**state["context"], "last_result": results}}

    async def synthesize_response(state):
        if state.get("response"):
            return {}
        res = state.get("results", {})
        if isinstance(res, dict) and "_confirm" in res:
            return {"response": res["_confirm"]}
        if isinstance(res, dict) and res:
            # Flatten list-valued entries (planner dual-indexes by tool) and
            # dedupe by string value so the same result isn't echoed twice.
            parts, seen = [], set()
            for v in res.values():
                items = v if isinstance(v, list) else [v]
                for x in items:
                    s = str(x)
                    if s not in seen:
                        seen.add(s)
                        parts.append(s)
            text = "\n".join(parts)
        else:
            text = str(res)
        return {"response": text or "（无内容）"}

    async def pii_mask_output(state):
        resp = state.get("response", "")
        m = pii.mask(resp)
        return {"response": m.masked_text}

    async def store_assistant_msg(state):
        try:
            await store.add_message(state["session_id"], state.get("user_id", ""), "assistant", state.get("response", ""))
        except Exception as e:
            logger.warning("store assistant msg failed: %s", e)
        return {}

    g.add_node("security_filter", security_filter)
    g.add_node("pii_mask_input", pii_mask_input)
    g.add_node("store_user_msg", store_user_msg)
    g.add_node("extract_facts", extract_facts)
    g.add_node("build_context", build_context)
    g.add_node("reason", reason)
    g.add_node("execute", execute)
    g.add_node("plan", plan)
    g.add_node("synthesize", synthesize_response)
    g.add_node("pii_mask_output", pii_mask_output)
    g.add_node("store_assistant_msg", store_assistant_msg)

    g.set_entry_point("security_filter")
    g.add_edge("security_filter", "pii_mask_input")
    g.add_edge("pii_mask_input", "store_user_msg")
    g.add_edge("store_user_msg", "extract_facts")
    g.add_edge("extract_facts", "build_context")
    g.add_edge("build_context", "reason")
    g.add_conditional_edges("reason", route_decision, {"execute": "execute", "plan": "plan", "synthesize": "synthesize"})
    g.add_edge("execute", "synthesize")
    g.add_edge("plan", "synthesize")
    g.add_edge("synthesize", "pii_mask_output")
    g.add_edge("pii_mask_output", "store_assistant_msg")
    g.add_edge("store_assistant_msg", END)

    compiled = g.compile(checkpointer=checkpointer)
    return compiled


async def make_checkpointer(db_path):
    """Create and start an AsyncSqliteSaver for the graph.

    LangGraph 1.x split sync/async savers: the sync ``SqliteSaver`` only works
    with ``graph.invoke``, while our nodes are async and run via ``ainvoke`` —
    so we must use ``AsyncSqliteSaver``. Its ``aiosqlite.Connection`` must be
    awaited to start the worker thread, which requires a running event loop;
    hence this factory is async and called from async ``build_components``.
    Returns ``None`` if the async sqlite deps are unavailable, so the graph
    compiles without persistence rather than failing.
    """
    try:
        import os

        import aiosqlite
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
    except Exception as e:
        logger.warning("async sqlite checkpointer unavailable: %s", e)
        return None
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    conn = aiosqlite.connect(db_path)
    await conn  # start the worker thread + open the sqlite connection
    saver = AsyncSqliteSaver(conn=conn)
    await saver.setup()  # create checkpoint tables
    return saver


async def _run_plan(plan_obj, context, dispatcher):
    from agents.planner import execute_plan
    return await execute_plan(plan_obj, context, dispatcher)


async def run_graph(graph, session_id, user_id, text):
    """Run one turn. Wrapped in a timeout so a hung/slow node can't hold the
    per-conversation lock past DingTalk's ~60s reply window — the caller gets
    an error reply instead of silence + retransmit storms.
    """
    config = {"configurable": {"thread_id": session_id}}
    payload = {"user_input": text, "session_id": session_id, "user_id": user_id}
    try:
        timeout = _graph_run_timeout()
        state = await asyncio.wait_for(graph.ainvoke(payload, config=config), timeout=timeout)
    except asyncio.TimeoutError:
        logger.warning("graph run timed out after %ss for session %s", _graph_run_timeout(), session_id)
        return "处理超时，请稍后重试"
    return state.get("response", "")


def _graph_run_timeout() -> float:
    """Whole-turn budget. Defaults below DingTalk's ~60s reply window so a
    reply always lands (even an error reply) instead of being dropped."""
    try:
        from config import get_settings
        return float(get_settings().graph_run_timeout_seconds)
    except Exception:
        return 55.0
