import pytest
from agents.planner import PlannerAgent, execute_plan
from agents.structured_output import PlannerOutput, PlanStepOutput


class FakeDispatcher:
    async def dispatch_step(self, tool, context):
        return f"done:{tool}"


@pytest.mark.asyncio
async def test_execute_dag_parallel():
    steps = [
        PlanStepOutput(id="s1", tool="search_web", args={}, depends_on=[]),
        PlanStepOutput(id="s2", tool="answer", args={}, depends_on=["s1"]),
    ]
    plan = PlannerOutput(intent="mixed", steps=steps)
    ctx = {}
    results = await execute_plan(plan, ctx, FakeDispatcher())
    assert results["s1"] == "done:search_web"
    assert results["s2"] == "done:answer"


@pytest.mark.asyncio
async def test_step_failure_does_not_block_independent():
    class FailFirst(FakeDispatcher):
        async def dispatch_step(self, tool, context):
            if tool == "search_web":
                raise RuntimeError("boom")
            return "ok"
    steps = [
        PlanStepOutput(id="s1", tool="search_web", depends_on=[]),
        PlanStepOutput(id="s2", tool="answer", depends_on=[]),
    ]
    plan = PlannerOutput(steps=steps)
    results = await execute_plan(plan, {}, FailFirst())
    assert "error" in str(results["s1"]).lower() or results["s1"].startswith("[")
    assert results["s2"] == "ok"


@pytest.mark.asyncio
async def test_same_tool_steps_do_not_collide():
    """Two steps using the same tool must both be retained under the tool key."""
    class Counting(FakeDispatcher):
        def __init__(self):
            self.n = 0
        async def dispatch_step(self, tool, context):
            self.n += 1
            return f"done:{tool}#{self.n}"
    steps = [
        PlanStepOutput(id="s1", tool="search_web", depends_on=[]),
        PlanStepOutput(id="s2", tool="search_web", depends_on=[]),
    ]
    plan = PlannerOutput(steps=steps)
    results = await execute_plan(plan, {}, Counting())
    # step.id keys keep each result individually
    assert results["s1"] == "done:search_web#1"
    assert results["s2"] == "done:search_web#2"
    # tool key is a list holding both, neither overwrites the other
    assert results["search_web"] == ["done:search_web#1", "done:search_web#2"]


def test_planner_prompt_contains_json_keyword():
    """DashScope json_mode requires the literal word 'json' in the messages;
    without it the Planner's structured-output call 400s and falls back to a
    single answer step, losing multi-step planning."""
    from agents.planner import PLANNER_PROMPT
    assert "json" in PLANNER_PROMPT.lower()
