"""Per-turn LLM pass that extracts memorable facts from a user message.

mem0-style auto extraction: every user turn, the masked input is sent to an
LLM which returns zero or more concise facts (preferences, background,
skills, identity, long-term goals). The graph then dedupes them against
existing user facts and stores the new ones — so the bot builds up long-term
memory without the user having to say "记住…".
"""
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
        try:
            bound = self._get_llm().with_structured_output(FactExtraction)
            result = await bound.ainvoke(messages)
        except Exception as e:
            logger.warning("fact extraction failed: %s", e)
            return []
        if isinstance(result, FactExtraction):
            raw = result.facts
        elif isinstance(result, dict):
            raw = result.get("facts", [])
        else:
            raw = []
        return [f.strip() for f in raw if f and f.strip()]
