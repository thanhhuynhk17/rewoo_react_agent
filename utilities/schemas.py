from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage
from typing import TypedDict, Annotated, List, Sequence
from pydantic import BaseModel, Field

# ------------------------------------------------------------------
# 1. Single step (Pydantic)
# ------------------------------------------------------------------
class ReWOOStep(BaseModel):
    task: str = Field(description="Short description of this step (what to do)")
    step_name: str = Field(description="Evidence token, e.g. '#E1'")
    agent_name: str = Field(description="Abstract identifier for the tool or reasoning agent to invoke")
    agent_input: str = Field(description="Exact string that will be fed to the chosen agent")
    completed: bool = Field(default=False, description="True once the step has been executed")

# ----------------------------------------------------------------------
# 2.  Re-defined state
# ----------------------------------------------------------------------
class ReWOOState(TypedDict):
    task: str
    origin_task: str
    plan_string: str
    steps: List[ReWOOStep]                       # <-- now strongly typed
    messages: Annotated[Sequence[BaseMessage], add_messages]
    results: dict # Example: {"#E1": "Paris", "#E2": "Confirmed by multiple sources."}
    result: str