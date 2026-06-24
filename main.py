import asyncio
import logging
import os
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI

# Disable LangSmith tracing — an invalid key makes every LLM call fire a 403
# POST to api.smith.langchain.com (noise + latency). langchain honors BOTH the
# new (LANGSMITH_*) and legacy (LANGCHAIN_*) env var names, so both must be
# turned off. This runs before any langchain import. To re-enable: set a valid
# LANGSMITH_API_KEY in .env and delete these lines.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"


def configure_logging():
    """Console logs show only app-level text flow; noisy libraries are quieted.

    httpx/openai request logs, LangSmith 403s, and pymilvus's non-fatal search
    ParamError (which dumps the full query vector) are suppressed so the console
    stays readable — just incoming/outgoing message text and app warnings.
    """
    # Make the Windows console tolerate emoji/UTF-8 in replies without crashing.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    # App loggers stay informative.
    for name in ("agents", "services", "main", "dingtalk"):
        logging.getLogger(name).setLevel(logging.INFO)
    # Noisy libraries: warnings/errors only (pymilvus CRITICAL to also mute the
    # caught vector-dump search error).
    for name in ("httpx", "httpcore", "openai", "langsmith", "urllib3", "dingtalk_stream"):
        logging.getLogger(name).setLevel(logging.WARNING)
    for name in ("pymilvus", "milvus"):
        logging.getLogger(name).setLevel(logging.CRITICAL)


configure_logging()
logger = logging.getLogger(__name__)


_components = None

# Per-conversation locks: the DingTalk stream fires on_message concurrently,
# so two messages on the same conversation can race (out-of-order replies +
# checkpointer state collisions). Serialize per conversation so replies land
# in arrival order and graph state stays consistent.
_conv_locks: dict[str, asyncio.Lock] = {}


def _conv_lock(conversation_id: str) -> asyncio.Lock:
    lock = _conv_locks.get(conversation_id)
    if lock is None:
        lock = asyncio.Lock()
        _conv_locks[conversation_id] = lock
    return lock


async def build_components():
    """Build (and memoize) the graph + run_graph.

    Async because the LangGraph 1.x checkpointer (AsyncSqliteSaver) must be
    started inside a running event loop. The built graph is cached for the app
    lifetime; the underlying aiosqlite connection stays open alongside it.
    """
    global _components
    if _components is not None:
        return _components
    from config import get_settings
    from services.security import SecurityFilter
    from services.pii_masker import get_pii_masker
    from services.oss_client import OSSClient
    from agents.memory.embedding import EmbeddingService
    from agents.memory.milvus_store import MilvusStore
    from agents.memory.user_fact_store import UserFactStore
    from agents.fact_extractor import FactExtractor
    from agents.summary_agent import SummaryAgent
    from agents.llm import get_llm, get_llm_with_search
    from agents.router import Router
    from agents.dispatcher import Dispatcher
    from agents.planner import PlannerAgent
    from agents.executor.search import SearchExecutor
    from agents.executor.repo import RepoExecutor
    from agents.executor.memory import MemoryExecutor
    from agents.executor.domain import DomainExecutor
    from agents.executor.wiki import WikiExecutor
    from agents.wiki.manager import WikiManager
    from agents.graph import build_graph, run_graph, make_checkpointer

    s = get_settings()
    security = SecurityFilter(max_length=s.max_message_length, block_injection=s.block_injection_patterns)
    pii = get_pii_masker()
    oss = OSSClient.from_settings(s)
    embedding = EmbeddingService(s.embedding_api_key, s.embedding_api_base, s.embedding_model, s.embedding_dim)
    store = MilvusStore(s.milvus_collection_conversations, s.embedding_dim, embedding=embedding)
    store.ensure_collection()
    fact_store = None
    if s.memory_facts_enabled:
        fact_store = UserFactStore(s.milvus_collection_facts, s.embedding_dim, embedding=embedding)
        try:
            fact_store.ensure_collection()
        except Exception as e:
            logger.warning("fact store init failed (long-term memory disabled): %s", e)
            fact_store = None
    # Auto fact extraction adds one LLM call per turn (mem0-style). Disabled
    # when facts are off or the user opts out via memory_auto_extract=False.
    fact_extractor = FactExtractor(get_llm()) if (fact_store and s.memory_auto_extract) else None
    # Rolling summary compresses long sessions; one extra LLM call only when a
    # session crosses the summarize threshold (not every turn).
    summary_agent = SummaryAgent(get_llm()) if s.memory_summarize_enabled else None
    router = Router(get_llm())
    planner = PlannerAgent(get_llm())
    wiki = None
    if s.wiki_enabled:
        try:
            wiki = WikiManager(s.obsidian_vault_path, oss=oss,
                               knowledge_folder=s.obsidian_knowledge_folder,
                               wiki_subfolder=s.wiki_subfolder, oss_prefix=s.oss_wiki_prefix)
            wiki.ensure_layout()
        except Exception as e:
            logger.warning("wiki init failed (wiki ingest disabled): %s", e)
            wiki = None
    executors = {
        "search": SearchExecutor(get_llm_with_search()),
        "repo": RepoExecutor(s.obsidian_vault_path, oss=oss, schedule_folder=s.obsidian_schedule_folder),
        "memory": MemoryExecutor(store, fact_store=fact_store),
        "domain": DomainExecutor(get_llm()),
        "wiki": WikiExecutor(get_llm(), wiki=wiki),
    }
    dispatcher = Dispatcher(executors)
    checkpointer = await make_checkpointer(s.checkpointer_db_path) if s.checkpointer_enabled else None
    graph = build_graph(dispatcher=dispatcher, planner=planner, router=router,
                        security=security, pii=pii, store=store, checkpointer=checkpointer,
                        fact_store=fact_store, fact_extractor=fact_extractor,
                        summary_agent=summary_agent, embedding=embedding)
    _components = (graph, run_graph)
    return _components


@asynccontextmanager
async def lifespan(app: FastAPI):
    await build_components()  # warm the cache (async: starts the checkpointer)
    asyncio.create_task(_start_dingtalk())
    yield


app = FastAPI(lifespan=lifespan)


async def _start_dingtalk():
    """Start the DingTalk stream client if credentials are configured.

    Skipped when creds are empty or placeholders so the app still boots for
    /health and tests.
    """
    from config import get_settings
    s = get_settings()
    app_key = (s.dingtalk_app_key or "").strip()
    app_secret = (s.dingtalk_app_secret or "").strip()
    if not app_key or app_key in ("your_app_key", "test") or not app_secret:
        logger.info("DingTalk credentials not configured, stream not started")
        return
    try:
        from dingtalk.client import DingTalkStreamClient

        async def on_message(incoming):
            # incoming is dingtalk_stream.ChatbotMessage
            text = ""
            try:
                texts = incoming.get_text_list() or []
                text = " ".join(texts).strip()
            except Exception:
                text = ""
            user_id = getattr(incoming, "sender_staff_id", "") or getattr(incoming, "sender_id", "") or "unknown"
            conversation_id = getattr(incoming, "conversation_id", "") or user_id
            if not text:
                return
            logger.info("收到消息 [user=%s conv=%s]: %s", user_id, conversation_id, text)
            async with _conv_lock(conversation_id):
                try:
                    graph, run = await build_components()
                    reply_text = await run(graph, conversation_id, user_id, text)
                except Exception as e:
                    logger.exception("run_graph failed for dingtalk message: %s", e)
                    reply_text = "处理失败，请稍后重试"
            logger.info("回复 [user=%s]: %s", user_id, reply_text)
            try:
                await asyncio.to_thread(client.reply, incoming, reply_text)
            except Exception as e:
                logger.error("dingtalk reply failed: %s", e)

        client = DingTalkStreamClient(app_key, app_secret, on_message)
        await client.start()
    except Exception as e:
        logger.error("DingTalk stream failed to start (app continues): %s", e)


async def chat_callback(conversation_id: str, user_id: str, text: str) -> str:
    graph, run = await build_components()
    return await run(graph, conversation_id, user_id, text)


@app.get("/health")
async def health():
    return {"status": "ok"}


if __name__ == "__main__":
    # 快速启动：python main.py
    # 等价于 python -m uvicorn main:app --reload --host 0.0.0.0 --port 8000
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
