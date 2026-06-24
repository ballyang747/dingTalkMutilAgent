from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # 钉钉
    dingtalk_app_key: str = ""
    dingtalk_app_secret: str = ""

    # LLM
    llm_api_key: str = ""
    llm_api_base: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    llm_model: str = "qwen3.6-max-preview"
    llm_search_model: str = ""  # 搜索专用模型（空则回退 llm_model）；用更快模型加速 search_web
    llm_enable_search: bool = True
    llm_search_extension: bool = True

    # Embedding
    embedding_api_key: str = ""
    embedding_api_base: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    embedding_model: str = "text-embedding-v2"
    embedding_dim: int = 1536

    # Milvus
    milvus_host: str = "localhost"
    milvus_port: int = 19530
    milvus_user: str = "root"
    milvus_password: str = "milvus"
    milvus_collection_conversations: str = "conversations"
    milvus_collection_knowledge: str = "knowledge"
    milvus_collection_facts: str = "user_facts"
    memory_facts_enabled: bool = True
    memory_auto_extract: bool = True
    memory_decay_half_life_days: float = 7.0
    memory_summarize_enabled: bool = True
    memory_summarize_threshold: int = 20
    memory_summarize_batch: int = 10

    # Obsidian / Vault
    obsidian_vault_path: str = "./vault"
    obsidian_schedule_folder: str = "日程"
    obsidian_knowledge_folder: str = "知识库"
    wiki_enabled: bool = True
    wiki_subfolder: str = "Wiki"
    oss_wiki_prefix: str = "wiki/"

    # PII
    enable_pii_masking: bool = True
    pii_use_gliner: bool = True  # GLiNER 语义补充（重，需 torch）；false 则纯正则（弱硬件部署建议 false）
    pii_model_path: str = "./models/gliner-pii-small-v1.0"

    # Security
    enable_security_filter: bool = True
    max_message_length: int = 4000
    block_injection_patterns: bool = True

    # OSS
    oss_endpoint: str = ""
    oss_bucket: str = ""
    oss_access_key_id: str = ""
    oss_access_key_secret: str = ""
    oss_schedule_prefix: str = "schedule/"

    # Tool guardrails
    tool_output_max_length: int = 4000
    tool_pii_check_writes: bool = False

    # Per-LLM-call timeout (seconds). A hung provider can't block a reply
    # longer than this; the whole turn is allowed ~3x this (multiple calls).
    llm_call_timeout_seconds: float = 30.0
    # Tool-dispatch timeout (seconds) — for execute (e.g. search_web), which
    # is legitimately slower than a classification call (web search + synth).
    tool_dispatch_timeout_seconds: float = 40.0
    # Whole-turn timeout (seconds). Caps the total so a reply always lands
    # within DingTalk's ~60s window (else DingTalk retransmits and the late
    # reply is dropped). Default 55 leaves a small margin.
    graph_run_timeout_seconds: float = 55.0
    # How many recent messages (chronological) to include as conversation
    # history each turn. Multi-turn continuity comes from here, not vector
    # search (which returns similar, not recent, messages).
    conversation_history_limit: int = 10
    # Per-recall-op timeout in build_context (embedding/Milvus/summarize).
    # Smaller than the LLM timeout so a slow embedding degrades to empty
    # history instead of blowing the turn budget.
    memory_recall_timeout_seconds: float = 10.0

    # Checkpointer
    checkpointer_enabled: bool = True
    checkpointer_db_path: str = "./data/checkpoints.sqlite"

    # LangSmith
    langsmith_api_key: str = ""
    langsmith_project: str = "dingtalk-poc"


@lru_cache
def get_settings() -> Settings:
    return Settings()
