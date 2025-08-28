import getpass
import os
import re
# from langchain_core.messages import BaseMessage, SystemMessage, ToolMessage

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph, START
from langchain_core.messages import HumanMessage
from typing import List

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


from react_agents import reasoning_agent, search_agent, agents_desc, format_agent_desc
agents_mapper = {
    "search_agent": search_agent,
    "reasoning_agent": reasoning_agent
}

formatted_agents_desc = format_agent_desc(agents_desc)
# Planner prompt (ReWOO, modified to use react_agent as the only tool)
# planner_prompt = """You are the Planner in a ReActPlanner pipeline.
# Do NOT execute any tools. Produce a step-by-step PLAN only.
# For each step:
# - Describe the action concisely (1–2 lines).
# - Select exactly ONE agent from the list.
# - Provide the exact INPUT you would pass to that agent.
# - Allocate ONE evidence placeholder (#E1, #E2, …) that will hold the result AFTER execution.
# - Optionally reference prior placeholders in later inputs.

# You have access to the following agents:
# {agents_desc}

# Constraints:
# - One #E per Plan, strictly increasing (#E1, #E2, …).
# - Do not include any observations or results—placeholders only.
# - Use the exact output format below, no extra prose.

# Output format (repeat per step):
# <plan>short description</plan>
# <evidence id="#Ek">agent_name[Input]</evidence>

# Example plan with 2 agents: internet_search_agent (Retrieve up-to-date or factual information from the web) & reasoning_agent (Perform logical reasoning, consistency checks, and validation of evidence.)

# Task: Find the capital city of France.

# <plan>Retrieve the capital city of France from a reliable source.</plan>
# <evidence id="#E1">internet_search_agent[What is the capital city of France?]</evidence>

# <plan>Sanity-check the retrieved answer for correctness.</plan>
# <evidence id="#E2">reasoning_agent[Is #E1 consistent with verified encyclopedic sources?]</evidence>

# Begin. Describe plans concisely, one #E per Plan.

# Task: {task}"""
planner_prompt = """You are the Planner in a ReAct pipeline.

Rules:  
- task: one short sentence describing the action; cite another step with its step_name when needed.  
- step_name: #E1, #E2, … in strict ascending order.  
- agent_name: the identifier of the tool or reasoning agent you intend to call.  
- agent_input: exact string you will send to that agent; earlier step_name tokens may be referenced.  
- completed: always false.

You have access to the following agents:
{agents_desc}

Task: {task}
"""
# Example output in case you have access internet_search_agent and reasoning_agent:
# [{{"task":"Retrieve the capital city of France from a reliable web source.","step_name":"#E1","agent_name":"internet_search_agent","agent_input":"What is the capital city of France?","completed":false}},{{"task":"Sanity-check the retrieved answer for correctness.","step_name":"#E2","agent_name":"reasoning_agent","agent_input":"Is #E1 consistent with verified encyclopedic sources?","completed":false}}]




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
    """
    LangGraph node that produces (or re-plans) a list of ReWOOStep objects.
    Returns a dict with key 'steps', or None when no replan is required.
    """
    task = state.get("task", None)
    logger.info("🔹 Planner started | task=%s", task)

    base_prompt = planner_prompt.format(agents_desc=agents_desc, task=task)

    # ------------------------------------------------------------------
    # Re-plan decision
    # ------------------------------------------------------------------
    steps = state.get("steps", None)
    results = state.get("results", None)
    if steps: # existing plan
        plan_str = render_step_for_prompt(steps, results)
        replan_prompt = (
            f"Current plan:\n{plan_str}\n\n"
            "Review the plan above. Re-plan only if any step is "
            "unclear, redundant, incomplete, or the task has changed."
        )
        decision = model_structured_replan.invoke("\n".join([base_prompt, replan_prompt]))
        if not decision.is_replan:
            logger.info("✅ Re-plan not required.")
            return None               # nothing to update

    # ------------------------------------------------------------------
    # Generate / re-generate plan
    # ------------------------------------------------------------------
    plan = model_structured_plan.invoke(base_prompt)

    if not plan.steps:
        logger.warning("❗ No steps generated for task=%s", task)
    else:
        logger.info("✅ Planner generated %d step(s).", len(plan.steps))
        logger.debug("Plan details:\n%s", render_step_for_prompt(plan.steps, results))

    return {"steps": plan.steps}


# Tool node (handles calls to react_agent)
def _get_current_task(state: ReWOOState):
    logger.debug("🔸 Determining current task step from state.")

    if "results" not in state or state["results"] is None:
        logger.info("No results found. Starting from step 1.")
        return 1

    if len(state["results"]) == len(state["steps"]):
        logger.info("✅ All steps completed.")
        return None
    else:
        current_task = len(state["results"]) + 1
        logger.info(f"Resuming at step {current_task}.")
        return current_task
    
async def agent_execution(state: ReWOOState):
    try:
        logger.info("🔧 Tool execution node started.")
        logger.debug("Incoming state to tool node:\n%s", state)

        _step = _get_current_task(state)
        if _step is None:
            logger.info("All steps already completed according to _get_current_task.")
            return {}

        _results = state.get("results") or {}
        step_obj = state["steps"][_step - 1]   # ReWOOStep
        agent_name = step_obj.agent_name
        agent_input = step_obj.agent_input

        var_lines = [f"{k} = {v}" for k, v in _results.items() if k in agent_input]
        resolved_input = agent_input
        if var_lines:
            resolved_input += "\n" + "\n".join(var_lines)
        logger.debug("Resolved agent input after substitution: %s", resolved_input)

        if agent_name in agents_mapper:
            result = await agents_mapper[agent_name].ainvoke(
                {"messages": [HumanMessage(content=resolved_input)]}
            )
            logger.info("✅ Agent '%s' completed step '%s'.", agent_name, step_obj.step_name)
            logger.debug("Agent result content: %s", result["messages"][-1])
        else:
            logger.error("❌ Unknown agent: %s", agent_name)
            raise ValueError(f"Unknown agent: {agent_name}")

        try:
            _results[step_obj.step_name] = str(result["messages"][-1].content.strip())
            # mark as completed
            state["steps"][_step - 1].completed = True
            
            logger.debug("Updated results after step %d: %s", _step, _results)
        except Exception as e:
            _results[step_obj.step_name] = f"Failed to execute task {step_obj.step_name}"
            logger.debug("Updated results after step %d: %s", _step, _results)

        return {"results": _results}
    except Exception as e:
        logger.exception("❗ Error during tool execution: %s", e)
        raise

# Conditional edge: review plan
def plan_router(state: ReWOOState):
    logger.debug("🔀 Routing plan starting.")
    logger.debug("Incoming state to plan_router:\n%s", state)
    steps = state.get("steps", None)
    if not steps:
        return "planner"
    has_pending = any(step.completed is False for step in steps)
    if has_pending:
        return "planner"
    else:
        return "solver"

# Conditional edge: decide if to continue or solve
def solve_router(state):
    logger.debug("🔀 Routing solve starting.")
    logger.debug("Incoming state to solve_router:\n%s", state)

    _step = _get_current_task(state)

    if _step is None:
        logger.info("📬 Routing to 'solver' — all steps complete.")
        return "solver"
    else:
        logger.info(f"↩️ Routing to 'agents' to continue at step {_step}.")
        return "agents"


# Solver prompt (uses evidence from react_agent results)
solver_prompt = """Solve the following task or problem. You have a step-by-step plan and \
evidence retrieved through the ReAct agent. Use the evidence carefully, as it may contain irrelevant information.

Plan:
{plan}

Evidence:
{evidence}

Now solve the task according to the provided evidence. Respond with the answer directly, no extra words.

Task:
{task}

Response:"""

# Solver node
def solve(state: ReWOOState):
    logger.info("🧠 Solver node activated.")
    steps = state.get("steps")
    results = state.get("results")
    
    plan = render_step_for_prompt(steps, results)
    evidence_lines = []
    for step_obj in steps:
        if step_obj.step_name in results:
            evidence_lines.append(f"{step_obj.step_name}: {results[step_obj.step_name]}")
    evidence = "\n".join(evidence_lines)
    logger.debug("Compiled evidence:\n%s", evidence)

    full_prompt = solver_prompt.format(
        plan=plan,
        evidence=evidence,
        task=state["task"]
    )
    logger.debug("Final solver prompt:\n%s", full_prompt)

    result = model.invoke(full_prompt)
    logger.info("✅ Final result generated by solver.")
    logger.debug("Solver result content:\n%s", result.content)
    return {"result": result.content}



# Build the graph
workflow = StateGraph(state_schema=ReWOOState)
workflow.add_node("planner", get_plan)
workflow.add_node("agents", agent_execution)
workflow.add_node("solver", solve)

workflow.add_edge(START, "planner")
workflow.add_edge("planner", "agents")
workflow.add_conditional_edges(
    "agents", # <- source node
    solve_router,
    {
        "agents": "agents", 
        "solver": "solver"
    }        # <- routing targets
)
workflow.add_conditional_edges(
    "agents", # <- source node
    plan_router,
    {
        "planner": "planner", 
        "solver": "solver"
    }        # <- routing targets
)
workflow.add_edge("solver", END)

# Compile the graph
graph = workflow.compile()
