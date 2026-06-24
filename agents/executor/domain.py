class DomainExecutor:
    def __init__(self, llm=None):
        self._llm = llm

    async def answer(self, user_input="", **ctx):
        if not user_input:
            return "我已收到你的消息。"
        from agents.llm import get_llm
        llm = self._llm or get_llm()
        # Include conversation history so the LLM can do multi-turn tasks
        # (summarize, follow-up, "what did we discuss"). Without this the
        # ANSWER path sees only the bare latest message and replies as if
        # there's no prior context.
        history = ctx.get("history", "")
        if history:
            messages = [
                ("system", "你是钉钉技术支持助手。下面是按时间顺序的对话历史，请结合历史回答用户最新的消息；如果用户要求总结/回顾，就基于历史总结。"),
                ("human", f"对话历史:\n{history}\n\n用户最新消息: {user_input}"),
            ]
        else:
            messages = [("system", "你是钉钉技术支持助手。"), ("human", user_input)]
        resp = await llm.ainvoke(messages)
        text = getattr(resp, "content", str(resp))
        if isinstance(text, list):
            text = " ".join(str(x) for x in text)
        return text
