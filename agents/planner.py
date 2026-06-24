import asyncio
import logging

from agents.structured_output import PlannerOutput, PlanStepOutput

logger = logging.getLogger(__name__)

PLANNER_PROMPT = """你是任务规划器。把用户请求分解为 steps，每个 step 有 id/tool/args/depends_on/reason。
可用 tool: search_web, read_note, write_note, query_todo, write_todo, delete_todo,
update_todo, complete_todo, delete_note, search_knowledge, recall, store, answer。
有副作用的写入(写日程/待办)设 risk_level=medium 且 requires_confirmation=false（MVP 自动执行）。
以 JSON 格式输出结构化 PlannerOutput。"""


class PlannerAgent:
    def __init__(self, llm=None):
        self._llm = llm

    def _get_llm(self):
        if self._llm is None:
            from agents.llm import get_llm
            self._llm = get_llm()
        return self._llm

    async def plan(self, user_input: str, context: dict) -> PlannerOutput:
        history = context.get("history", "")
        messages = [("system", PLANNER_PROMPT), ("human", f"历史:\n{history}\n用户:{user_input}")]
        try:
            bound = self._get_llm().with_structured_output(PlannerOutput)
            result = await bound.ainvoke(messages)
            if isinstance(result, PlannerOutput):
                return result
            if isinstance(result, dict):
                return PlannerOutput(**result)
        except Exception as e:
            logger.warning("planner failed: %s", e)
        return PlannerOutput(intent="general_chat",
                             steps=[PlanStepOutput(
                                 id="step_1", tool="answer")],
                             reasoning="fallback")


async def execute_plan(plan: PlannerOutput, context: dict, dispatcher) -> dict:
    if plan.requires_confirmation:
        return {"_confirm": f"此操作风险较高({plan.risk_level})，回复\"确认\"以执行"}
    results: dict = {}
    steps = {s.id: s for s in plan.steps}
    done: set = set()

    async def run_step(step):
        merged = dict(context)
        merged["step"] = step
        merged["results"] = results
        try:
            res = await dispatcher.dispatch_step(step.tool, merged)
        except Exception as e:
            logger.warning("step %s failed: %s", step.id, e)
            res = f"[步骤失败: {e}]"
        results[step.id] = res
        # Dual index by tool name (spec feature). Use a list so two steps
        # sharing a tool don't silently overwrite each other's result.
        results.setdefault(step.tool, []).append(res)
        return res

    while len(done) < len(steps):
        ready = [s for sid, s in steps.items()
                 if sid not in done and all(d in done for d in s.depends_on)]
        if not ready:
            break
        await asyncio.gather(*(run_step(s) for s in ready))
        for s in ready:
            done.add(s.id)
    return results
