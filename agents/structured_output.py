from pydantic import BaseModel, Field


class ReasonerOutput(BaseModel):
    action: str = Field(description="SEARCH_WEB|QUERY_TODO|WRITE_TODO|DELETE_TODO|UPDATE_TODO|COMPLETE_TODO|SEARCH_KNOWLEDGE|STORE_FACT|RECALL_FACTS|WIKI_INGEST|WIKI_QUERY|WIKI_LINT|ANSWER|PLAN")
    intent: str = ""
    requires_planner: bool = False
    reasoning: str = ""


class PlanStepOutput(BaseModel):
    id: str
    tool: str
    args: dict = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list)
    reason: str = ""


class PlannerOutput(BaseModel):
    intent: str = "general_chat"
    requires_confirmation: bool = False
    risk_level: str = "low"
    steps: list[PlanStepOutput] = Field(default_factory=list)
    reasoning: str = ""
