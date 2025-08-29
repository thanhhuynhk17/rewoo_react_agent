import getpass
import os
import re
from langchain_core.messages import SystemMessage, ToolMessage, HumanMessage

from langgraph.graph import END, StateGraph, START
from typing import List
from langgraph.types import Command, interrupt

from utilities.logging_setup import logger

# Set API keys if not already set
def _set_if_undefined(var: str):
    if not os.environ.get(var):
        os.environ[var] = getpass.getpass(f"Please enter your {var}: ")

_set_if_undefined("OPENAI_API_KEY")
_set_if_undefined("TAVILY_API_KEY")


from utilities.schemas import ReWOOStep, ReWOOState
from utilities.model_helpers import load_model, load_structured_output_model
# Initialize the model
base_url = os.getenv("OPENAI_BASE_URL", "your_base_url")
model = load_model(base_url)
model_structured_output = load_structured_output_model(base_url)


from sub_agents.react_agents import reasoning_agent, \
    search_agent, agents_desc, format_agent_desc

formatted_agents_desc = format_agent_desc(agents_desc)

planner_prompt = """"You are an agent that plans the exact steps required to complete the given task.

Rules:
- task: one short sentence describing the action; cite another step by using step_name explicitly (prefer #E1, #E2, #E3 instead of from #E1 to #E3).
- step_name: #E1, #E2, … in strict ascending order.
- agent_name: the identifier of the tool or reasoning agent you intend to call.
- agent_input: exact string you will send to that agent; earlier step_name tokens may be referenced.
- completed: always false.

You have access to the following agents:
{agents_desc}


Origin task:
{origin_task}

Redefined task:
{task}"""

redefine_task_sys_prompt = """
You are an assistant that redefines a task based on a conversation history.

Your goal is to understand what the user is trying to achieve, and restate the user's task in a clear, specific, and actionable way.

The incoming task may be a follow-up that depends on earlier messages, or it may be an entirely new, unrelated request.  
Use the conversation history only when it is truly relevant; otherwise treat the latest user message as a standalone task.

Please summarize the most recent user intent as a clearly defined task.
Respond only with the task, no extra explanation.
"""


# Planner chain and node
from utilities.prompt_helpers import render_step_for_prompt
from pydantic import BaseModel, Field

# ------------------------------------------------------------------
# Pydantic wrappers for structured LLM output
# ------------------------------------------------------------------
class Plan(BaseModel):
    steps: List[ReWOOStep]

class RePlanDecision(BaseModel):
    is_replan: bool = Field(
        description="True if the system should discard the current plan and re-plan."
    )

# Pre-bound LLM wrappers
model_structured_plan  = model_structured_output.with_structured_output(Plan)
model_structured_replan = model_structured_output.with_structured_output(RePlanDecision)

# ------------------------------------------------------------------
# Planner node
# ------------------------------------------------------------------
def get_plan(state: ReWOOState) -> any:
    logger.info("🔍 get_plan | start")

    if len(state["messages"])==0 or (not isinstance(state["messages"][-1], HumanMessage)):
        logger.error("🔍 get_plan | no HumanMessage")
        raise ValueError("Expected a HumanMessage to start the agent")

    human_msg = state["messages"][-1]
    origin_task = human_msg.content.strip()
    logger.info("🔍 get_plan | origin_task=%s", origin_task)

    task = model.invoke([SystemMessage(content=redefine_task_sys_prompt)]+ state["messages"]).content
    logger.info("🔍 get_plan | redefined_task=%s", task)

    base_prompt = planner_prompt.format(
        agents_desc=agents_desc, 
        origin_task=origin_task,
        task=task)

    steps = state.get("steps", None)
    results = state.get("results", None)
    if steps:
        plan_str = render_step_for_prompt(steps, results)
        replan_prompt = (f"Current plan:\n{plan_str}\n\n"
                         "Review the plan above. Re-plan only if any step is "
                         "unclear, redundant, incomplete, or the task has changed.")
        replan_msg = HumanMessage(content="\n".join([base_prompt, replan_prompt]))
        decision = model_structured_replan.invoke(state["messages"]+ [replan_msg])
        logger.info("🔍 get_plan | replan_decision=%s", decision.is_replan)
        if not decision.is_replan:
            return None

    plan_msg = HumanMessage(content=base_prompt)
    if len(state["messages"]) == 1:
        plan = model_structured_plan.invoke([plan_msg])
    else:
        plan = model_structured_plan.invoke(state["messages"][:1]+ [plan_msg])
    # plan = interrupt(f"Please provide feedback:\n{plan}")

    logger.info("🔍 get_plan | steps=%d", len(plan.steps or []))
    return {
        "messages": [human_msg],
        "origin_task": origin_task,
        "task": task,
        "steps": plan.steps,
        "results": {}
    }


# Tool node (handles calls to react_agent)
def _get_current_task(state: ReWOOState):
    logger.info("🔍 _get_current_task | results=%d steps=%d", len(state.get("results",{})), len(state.get("steps",[])))
    if not state.get("results"):
        return 1
    if len(state["results"]) == len(state["steps"]):
        return None
    return len(state["results"]) + 1
    
async def agent_execution(state: ReWOOState):
    logger.info("🔍 agent_execution | start")
    try:
        _step = _get_current_task(state)
        if _step is None:
            logger.info("🔍 agent_execution | all_done")
            return {}

        step_obj = state["steps"][_step - 1]
        agent_name = step_obj.agent_name
        agent_input = step_obj.agent_input
        logger.info("🔍 agent_execution | step=%s agent=%s", step_obj.step_name, agent_name)

        _results = state.get("results") or {}
        var_lines = [f"{k} = {v}" for k, v in _results.items() if k in agent_input]
        resolved_input = agent_input
        if var_lines:
            resolved_input += "\n" + "\n".join(var_lines)
        logger.info("🔍 agent_execution | resolved_input=%s", resolved_input)

        # FIXME: move geoda_agent & agents_mapper to global definition
        geoda_agent = await get_geoda_react_agent()
        agents_mapper = {
            "search_agent": search_agent,
            # "reasoning_agent": reasoning_agent,
            # "geoda_agent": geoda_agent
        }

        if agent_name in agents_mapper:
            result = await agents_mapper[agent_name].ainvoke(
                {"messages": [HumanMessage(content=resolved_input)]})
            logger.info("🔍 agent_execution | done step=%s", step_obj.step_name)
        else:
            logger.error("🔍 agent_execution | unknown_agent=%s", agent_name)
            raise ValueError(f"Unknown agent: {agent_name}")

        try:
            _results[step_obj.step_name] = str(result["messages"][-1].content.strip())
            state["steps"][_step - 1].completed = True
            logger.info("🔍 agent_execution | saved step=%s", step_obj.step_name)
        except Exception as e:
            _results[step_obj.step_name] = f"Failed to execute task {step_obj.step_name}"
            logger.exception("🔍 agent_execution | save_error step=%s", step_obj.step_name)

    except Exception as e:
        logger.exception("🔍 agent_execution | runtime_error")
        _results[step_obj.step_name] = f"Error during agent {agent_name} execution:\n{e}"
    finally:
        return {"results": _results}


# Conditional edge: review plan
def agent_router(state: ReWOOState):
    """
    Decide the next node after each `agents` execution.
    1. If we have fewer results than steps → still executing → back to `agents`.
    2. If we have the same number of results as steps, but any step is still
       marked as incomplete (failed) → re-plan via `planner`.
    3. Otherwise → everything is done → move to `solver`.
    """
    logger.info("🔍 agent_router | start")
    steps   = state.get("steps", [])
    results = state.get("results", {})

    # Still running steps?
    if len(results) < len(steps):
        logger.info("🔍 agent_router | steps=%d results=%d -> continue agents",
                    len(steps), len(results))
        return "agents"

    # All steps executed; any still incomplete?
    has_pending = any(step.completed is False for step in steps)
    if has_pending:
        logger.info("🔍 agent_router | some steps failed -> re-plan")
        return "planner"

    # All good
    logger.info("🔍 agent_router | all steps complete -> solver")
    return "solver"

# Solver prompt (uses evidence from react_agent results)
solver_prompt = """Solve the following task or problem. You have a step-by-step plan and \
evidence retrieved through the ReAct agent. Use the evidence carefully, as it may contain irrelevant information.

Plan:
{plan}

Evidence:
{evidence}

Now solve the task according to the provided evidence.
Please respond in a clear and conversational tone. (MUST BE IN VIETNAMESE)

Origin task:
{origin_task}

Redefined task:
{task}

Response:"""

# Solver node
def solve(state: ReWOOState):
    logger.info("🔍 solve | start")
    steps = state.get("steps")
    results = state.get("results")
    plan = render_step_for_prompt(steps, results)
    evidence_lines = [f"{step_obj.step_name}: {results[step_obj.step_name]}"
                      for step_obj in steps or [] if step_obj.step_name in (results or {})]
    evidence = "\n".join(evidence_lines)
    logger.info("🔍 solve | evidence=%d lines", len(evidence_lines))

    full_prompt = solver_prompt.format(
        plan=plan, 
        evidence=evidence, 
        origin_task=state["origin_task"],
        task=state["task"])
    result = model.invoke(full_prompt)
    logger.info("🔍 solve | done")
    return {
        "result": result.content,
        "messages": [result],
        "task": "",
        "steps": [],
        "results": {},
    }


# Build the graph
workflow = StateGraph(state_schema=ReWOOState)
workflow.add_node("planner", get_plan)
workflow.add_node("agents", agent_execution)
workflow.add_node("solver", solve)

workflow.add_edge(START, "planner")
workflow.add_edge("planner", "agents")
workflow.add_conditional_edges(
    "agents",
    agent_router,
    {
        "agents": "agents",
        "planner": "planner",
        "solver": "solver",
    })

workflow.add_edge("solver", END)

# Compile the graph
graph = workflow.compile()