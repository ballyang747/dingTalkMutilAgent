"""Per-turn LLM pass that extracts memorable facts from a user message.

mem0-style auto extraction: every user turn, the masked input is sent to an
LLM which returns zero or more concise facts (preferences, background,
skills, identity, long-term goals). The graph then dedupes them against
existing user facts and stores the new ones — so the bot builds up long-term
memory without the user having to say "记住…".
"""
import json
import logging

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class FactExtraction(BaseModel):
    facts: list[str] = Field(default_factory=list,
                             description="值得长期记忆的事实；无则空列表")


SYSTEM_PROMPT = """你从用户消息中抽取值得长期记忆的事实（用户偏好、背景、身份、技能、长期目标等）。
规则:
- 只抽取与用户本人相关的稳定事实，忽略一次性请求（如"查天气""加todo""删待办"）。
- 每条事实用简短陈述句，省略主语（如"喜欢用 python""角色是後端工程師""团队用飞书"）。
- 不要包含"用户说""他""记住"等前缀。
- 没有可记忆的事实时返回空列表。
以 JSON 格式输出结构化结果。"""


def _coerce_facts(result) -> list[str]:
    """Normalize whatever the LLM returned into a clean list of fact strings.

    Tolerates: FactExtraction object, a bare list (DashScope sometimes returns
    the inner array for a single-field schema), or a dict with a ``facts`` key.
    """
    if isinstance(result, FactExtraction):
        raw = result.facts
    elif isinstance(result, list):
        raw = result
    elif isinstance(result, dict):
        raw = result.get("facts", [])
    else:
        raw = []
    return [str(f).strip() for f in raw if f and str(f).strip()]


def _parse_json_facts(text: str) -> list[str]:
    """Best-effort JSON parse of a plain-LLM reply into fact strings.

    Handles ``{"facts": [...]}``, a bare ``[...]`` array, and text with
    surrounding prose. Returns [] on any parse failure.
    """
    if not text:
        return []
    # try object form first
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 < end:
        try:
            obj = json.loads(text[start:end + 1])
            if isinstance(obj, dict):
                return [str(f).strip() for f in obj.get("facts", []) if f and str(f).strip()]
            if isinstance(obj, list):
                return [str(f).strip() for f in obj if f and str(f).strip()]
        except Exception:
            pass
    # try bare array form
    s, e = text.find("["), text.rfind("]")
    if s >= 0 < e:
        try:
            arr = json.loads(text[s:e + 1])
            return [str(f).strip() for f in arr if f and str(f).strip()]
        except Exception:
            pass
    return []


class FactExtractor:
    def __init__(self, llm=None):
        self._llm = llm

    def _get_llm(self):
        if self._llm is not None:
            return self._llm
        from agents.llm import get_llm
        self._llm = get_llm()
        return self._llm

    async def extract(self, user_input: str) -> list[str]:
        if not user_input or not user_input.strip():
            return []
        messages = [("system", SYSTEM_PROMPT), ("human", user_input)]
        llm = self._get_llm()
        try:
            bound = llm.with_structured_output(FactExtraction)
            result = await bound.ainvoke(messages)
            # Some providers return a bare list for a single-field schema.
            return _coerce_facts(result)
        except Exception as e:
            # with_structured_output raises when the model returns something the
            # parser can't validate (e.g. DashScope's bare list for a
            # single-field schema). This is expected for some providers, so
            # fall back to a plain ainvoke + JSON parse at debug level — only
            # warn if the fallback also fails.
            logger.debug("fact extraction structured failed, trying JSON fallback: %s", e)
        try:
            resp = await llm.ainvoke(messages)
            text = getattr(resp, "content", str(resp))
            if isinstance(text, list):
                text = " ".join(str(x) for x in text)
            return _parse_json_facts(text)
        except Exception as e:
            logger.warning("fact extraction fallback failed: %s", e)
            return []
