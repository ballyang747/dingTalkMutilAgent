class DomainExecutor:
    def __init__(self, llm=None):
        self._llm = llm
    async def answer(self, user_input="", **ctx):
        if not user_input:
            return "我已收到你的消息。"
        from agents.llm import get_llm
        llm = self._llm or get_llm()
        resp = await llm.ainvoke(user_input)
        return resp.content if hasattr(resp, "content") else str(resp)
