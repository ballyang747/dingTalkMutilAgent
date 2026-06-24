from functools import lru_cache
from config import get_settings


@lru_cache
def get_llm():
    from langchain_openai import ChatOpenAI
    s = get_settings()
    return ChatOpenAI(model=s.llm_model, api_key=s.llm_api_key, base_url=s.llm_api_base, temperature=0.3)


@lru_cache
def get_llm_with_search():
    from langchain_openai import ChatOpenAI
    s = get_settings()
    # search_web 走 enable_search，慢且重；允许单独配一个更快的模型
    # （LLM_SEARCH_MODEL），分类/抽取仍用 LLM_MODEL 保证质量。
    model = s.llm_search_model or s.llm_model
    return ChatOpenAI(
        model=model, api_key=s.llm_api_key, base_url=s.llm_api_base,
        temperature=0.3,
        extra_body={
            "enable_search": s.llm_enable_search,
            "search_options": {"enable_result_wrapper": s.llm_search_extension},
        },
    )
