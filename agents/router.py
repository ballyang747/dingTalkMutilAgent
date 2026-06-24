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
WIKI_INGEST (用户粘贴一段较长的文章/资料并要求归档/存入知识库，如"归档这篇文章: ..."),
WIKI_QUERY (用户问知识库里有什么/查 wiki/基于已归档内容提问，如"知识库里关于 Rust 的内容"),
WIKI_LINT (用户要求检查知识库健康/体检/排查 wiki 问题，如"检查一下知识库"),
ANSWER (普通问答), PLAN (需多步规划)。
以 JSON 格式输出，形如 {"action": "...", "intent": "...", "requires_planner": false, "reasoning": "..."}。"""

_KNOWN_FIELDS = ("action", "intent", "requires_planner", "reasoning")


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
        """Classify intent via a plain ainvoke + JSON parse.

        We deliberately avoid ``with_structured_output``: on DashScope it's
        much slower for this schema (function-calling overhead measured at
        ~20s vs ~10s for a plain call), which ate a third of the DingTalk
        reply window every turn. The prompt asks for JSON and we parse it
        tolerantly; on any failure we fall back to ANSWER.
        """
        history = context.get("history", "")
        messages = [("system", SYSTEM_PROMPT), ("human", f"历史:\n{history}\n用户:{user_input}")]
        try:
            resp = await self._get_llm().ainvoke(messages)
            text = getattr(resp, "content", str(resp))
            if isinstance(text, list):
                text = " ".join(str(x) for x in text)
            out = self._json_fallback(text)
            if out is not None:
                return out
        except Exception as e:
            logger.warning("router classify failed: %s", e)
        return ReasonerOutput(action="ANSWER", intent="general_chat", reasoning="fallback")

    @staticmethod
    def _json_fallback(text: str):
        """Parse the first {...} block in text into a ReasonerOutput.

        Tolerant of extra/missing fields (only known fields are kept). Returns
        None if no JSON found, so the caller can apply its own default.
        """
        try:
            start = text.find("{")
            end = text.rfind("}")
            if start >= 0 and end > start:
                obj = json.loads(text[start:end + 1])
                if isinstance(obj, dict):
                    known = {k: obj[k] for k in _KNOWN_FIELDS if k in obj}
                    return ReasonerOutput(**known)
        except Exception:
            pass
        return None
