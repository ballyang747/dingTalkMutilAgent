class SearchExecutor:
    def __init__(self, llm=None):
        self._llm = llm
    async def search_web(self, query="", user_input="", **ctx):
        q = query or user_input
        if not q:
            return "请提供搜索关键词"
        from agents.llm import get_llm_with_search
        llm = self._llm or get_llm_with_search()
        resp = await llm.ainvoke(q)
        return resp.content if hasattr(resp, "content") else str(resp)
