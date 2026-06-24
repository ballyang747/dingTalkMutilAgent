import json
import logging

from agents.structured_output import ReasonerOutput

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """你是意图分类器。根据用户消息输出 action:
SEARCH_WEB (联网搜索), QUERY_TODO (查待办), WRITE_TODO (写待办),
DELETE_TODO (删待办), UPDATE_TODO (改待办), COMPLETE_TODO (标记待办完成),
SEARCH_KNOWLEDGE (查知识库),
STORE_FACT (用户要求记住某事/偏好/背景，如"记住我喜欢…") ,
RECALL_FACTS (用户问你还记得我什么/我的偏好/关于我的事),
ANSWER (普通问答), PLAN (需多步规划)。
以 JSON 格式输出结构化结果。"""


class Router:
    def __init__(self, llm=None):
        self._llm = llm

    def _get_llm(self):
        if self._llm is not None:
            return self._llm
        from agents.llm import get_llm
        self._llm = get_llm()
        return self._llm

    async def classify(self, user_input: str, context: dict) -> ReasonerOutput:
        history = context.get("history", "")
        messages = [("system", SYSTEM_PROMPT), ("human", f"历史:\n{history}\n用户:{user_input}")]
        try:
            bound = self._get_llm().with_structured_output(ReasonerOutput)
            result = await bound.ainvoke(messages)
            if isinstance(result, ReasonerOutput):
                return result
            if isinstance(result, dict):
                return ReasonerOutput(**result)
            return self._json_fallback(str(result))
        except Exception as e:
            logger.warning("router structured failed: %s", e)
            return ReasonerOutput(action="ANSWER", intent="general_chat", reasoning="fallback")

    @staticmethod
    def _json_fallback(text: str) -> ReasonerOutput:
        try:
            start = text.find("{")
            end = text.rfind("}")
            if start >= 0 and end > start:
                return ReasonerOutput(**json.loads(text[start:end+1]))
        except Exception:
            pass
        return ReasonerOutput(action="ANSWER", intent="general_chat")
