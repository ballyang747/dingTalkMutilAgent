import os
os.environ.setdefault("DINGTALK_APP_KEY", "test")
os.environ.setdefault("DINGTALK_APP_SECRET", "test")
os.environ.setdefault("LLM_API_KEY", "test")
os.environ.setdefault("EMBEDDING_API_KEY", "test")
# Tests don't go through main.py, so disable LangSmith tracing here too —
# otherwise the suite spams 403s against api.smith.langchain.com.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
