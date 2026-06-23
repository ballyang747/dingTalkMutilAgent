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
    return ChatOpenAI(
        model=s.llm_model, api_key=s.llm_api_key, base_url=s.llm_api_base,
        temperature=0.3,
        model_kwargs={"extra_body": {
            "enable_search": s.llm_enable_search,
            "search_options": {"enable_result_wrapper": s.llm_search_extension},
        }},
    )
