import inspect


class Dispatcher:
    TOOL_MAP: dict[str, tuple[str, str]] = {
        "search_web": ("search", "search_web"),
        "search_knowledge": ("repo", "search_knowledge"),
        "read_note": ("repo", "read_note"),
        "write_note": ("repo", "write_note"),
        "query_todo": ("repo", "query_todo"),
        "write_todo": ("repo", "write_todo"),
        "delete_todo": ("repo", "delete_todo"),
        "update_todo": ("repo", "update_todo"),
        "complete_todo": ("repo", "complete_todo"),
        "delete_note": ("repo", "delete_note"),
        "recall": ("memory", "recall"),
        "store": ("memory", "store"),
        "store_fact": ("memory", "store_fact"),
        "recall_facts": ("memory", "recall_facts"),
        "wiki_ingest": ("wiki", "ingest"),
        "wiki_query": ("wiki", "query"),
        "wiki_lint": ("wiki", "lint"),
        "answer": ("domain", "answer"),
    }

    def __init__(self, executors: dict):
        self.executors = executors

    def has_tool(self, name: str) -> bool:
        return name.lower() in self.TOOL_MAP

    async def dispatch_step(self, tool: str, context: dict):
        key = tool.lower()
        if key not in self.TOOL_MAP:
            return f"[未知工具: {tool}]"
        executor_key, method_name = self.TOOL_MAP[key]
        executor = self.executors[executor_key]
        method = getattr(executor, method_name)
        step = context.get("step")
        merged = dict(context)
        if step is not None and getattr(step, "args", None):
            merged.update(step.args)
        result = method(**merged) if not inspect.iscoroutinefunction(method) else await method(**merged)
        if inspect.isawaitable(result):
            result = await result
        return result
