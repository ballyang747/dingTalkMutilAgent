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
