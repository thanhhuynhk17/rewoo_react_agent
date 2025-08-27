import getpass
import os
import re
from typing import Annotated, List, Sequence, TypedDict
from langchain_core.messages import BaseMessage, SystemMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph, START
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage

import logging

# Create logger
logger = logging.getLogger("planner")
logger.setLevel(logging.DEBUG)  # capture everything

# File handler
file_handler = logging.FileHandler("react_planner.log", mode="a", encoding="utf-8")
file_handler.setLevel(logging.DEBUG)

# Console handler
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)

# Formatter
formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s - %(message)s")
file_handler.setFormatter(formatter)
console_handler.setFormatter(formatter)

# Remove old handlers (avoid duplicates)
if logger.handlers:
    logger.handlers.clear()

# Add both handlers
logger.addHandler(file_handler)
logger.addHandler(console_handler)

# Set API keys if not already set
def _set_if_undefined(var: str):
    if not os.environ.get(var):
        os.environ[var] = getpass.getpass(f"Please enter your {var}: ")

_set_if_undefined("OPENAI_API_KEY")
_set_if_undefined("TAVILY_API_KEY")

# Define the combined state
class ReWOOState(TypedDict):
    task: str
    plan_string: str
    steps: List
    messages: Annotated[Sequence[BaseMessage], add_messages]
    result: str

# Initialize the model
base_url = os.getenv("OPENAI_BASE_URL", "your_base_url")
model = ChatOpenAI(
    model="qwen3-30b-a3b",
    base_url=base_url,
    api_key="dummy_key",
    temperature=0.6,
    top_p=0.95,
    extra_body={
        "top_k": 20, 
        "min_p": 0.0,
        # "repeat_penalty": 1.05,
    },
    streaming=True,
)


# ===================
# Agents description
# ===================
from react_agents import reasoning_agent, search_agent
agents_mapper = {
    "search_agent": search_agent,
    "reasoning_agent": reasoning_agent
}
agents_desc = [
    {
        "name": "search_agent",
        "description": (
            "Useful for retrieving up-to-date or factual information from the internet.\n"
            "Takes a natural language query as input and returns a concise, relevant answer.\n"
            "Best used when external knowledge beyond the current context is required."
        )
    },
    {
        "name": "reasoning_agent",
        "description": (
            "Useful for logical reasoning, consistency checks, and validation of information.\n"
            "Takes a statement or evidence as input and produces a structured, concise reasoning output.\n"
            "Best used when critical thinking, inference, or verification is needed."
        )
    }
]

def format_agent_desc(agent_desc):
    lines = []
    for agent in agent_desc:
        lines.append(f"{agent['name']}:\n- {agent['description']}\n")
    return "\n".join(lines)

formatted_agents_desc = format_agent_desc(agents_desc)
# Planner prompt (ReWOO, modified to use react_agent as the only tool)
planner_prompt = """You are the Planner in a ReActPlanner pipeline.
Do NOT execute any tools. Produce a step-by-step PLAN only.
For each step:
- Describe the action concisely (1–2 lines).
- Select exactly ONE agent from the list.
- Provide the exact INPUT you would pass to that agent.
- Allocate ONE evidence placeholder (#E1, #E2, …) that will hold the result AFTER execution.
- Optionally reference prior placeholders in later inputs.

You have access to the following agents:
{agents_desc}

Constraints:
- One #E per Plan, strictly increasing (#E1, #E2, …).
- Do not include any observations or results—placeholders only.
- Use the exact output format below, no extra prose.

Output format (repeat per step):
<plan>short description</plan>
<evidence id="#Ek">agent_name[Input]</evidence>

Example plan with 2 agents: internet_search_agent (Retrieve up-to-date or factual information from the web) & reasoning_agent (Perform logical reasoning, consistency checks, and validation of evidence.)

Task: Find the capital city of France.

<plan>Retrieve the capital city of France from a reliable source.</plan>
<evidence id="#E1">internet_search_agent[What is the capital city of France?]</evidence>

<plan>Sanity-check the retrieved answer for correctness.</plan>
<evidence id="#E2">reasoning_agent[Is #E1 consistent with verified encyclopedic sources?]</evidence>

Begin. Describe plans concisely, one #E per Plan.

Task: {task}"""


# Planner chain and node
planner_template = ChatPromptTemplate.from_template(planner_prompt)
planner = planner_template | model

def get_plan(state: ReWOOState):
    logger.debug("State:\n%s", state)
    logger.info("Planner started")

    task = state["task"]
    logger.info("Received task: %s", task)

    result = planner.invoke({
        "task": task, 
        "agents_desc": formatted_agents_desc
    })
    logger.debug("Planner raw output:\n%s", result.content)

    regex_pattern = r"<plan>(.*?)</plan>\s*<evidence id=\"(#E\d+)\">(.*?)\[(.*?)\]</evidence>"
    matches = re.findall(regex_pattern, result.content)
    if not matches:
        logger.warning("No steps matched for task: %s", task)
        
    return {"plan_string": result.content, "steps": matches}


# Tool node (handles calls to react_agent)
def _get_current_task(state: ReWOOState):
    if "results" not in state or state["results"] is None:
        return 1
    if len(state["results"]) == len(state["steps"]):
        return None
    else:
        return len(state["results"]) + 1
    
async def tool_execution(state: ReWOOState):
    """Worker node that executes the tools of a given plan."""
    try:
        _step = _get_current_task(state)
        _, step_name, agent_name, agent_input = state["steps"][_step - 1]

        logger.info(f"Executing step {_step}: {step_name} with agent {agent_name}")
        logger.debug(f"Initial agent_input: {agent_input}")

        _results = (state.get("results") or {})

        # Replace placeholders in input with past results
        for k, v in _results.items():
            agent_input = agent_input.replace(k, v)

        logger.debug(f"Resolved agent_input after substitutions: {agent_input}")

        if agent_name in agents_mapper:
            result = await agents_mapper[agent_name].ainvoke(
                {"messages": [HumanMessage(content=agent_input)]}
            )

            logger.info(f"Agent {agent_name} produced result for step {step_name}:\n{result}")
        else:
            logger.error(f"Unknown agent: {agent_name}")
            raise ValueError(f"Unknown agent: {agent_name}")
        # TODO: handle result["messages"][-1] not AIMessage instance
        _results[step_name] = str(result["messages"][-1].content.strip())

        logger.debug(f"Updated results: {_results}")

        return {"results": _results}

    except Exception as e:
        logger.exception(f"Error during tool_execution: {e}")
        raise

# Conditional edge: decide if to continue or solve
def _route(state):
    _step = _get_current_task(state)
    if _step is None:
        # We have executed all tasks
        return "solver"
    else:
        # We are still executing tasks, loop back to the "tool" node
        return "tools"

# Solver prompt (uses evidence from react_agent results)
solver_prompt = """Solve the following task or problem. You have a step-by-step plan and \
evidence retrieved through the ReAct agent. Use the evidence carefully, as it may contain irrelevant information.

Plan: {plan}

Evidence:
{evidence}

Now solve the task according to the provided evidence. Respond with the answer directly, no extra words.

Task: {task}
Response:"""

# Solver node
def solve(state: ReWOOState):
    plan = state["plan_string"]
    # Extract evidence from tool observations in messages
    evidence = "\n".join([f"Observation: {msg.content}" for msg in state["messages"] if isinstance(msg, ToolMessage)])
    full_prompt = solver_prompt.format(plan=plan, evidence=evidence, task=state["task"])
    result = model.invoke(full_prompt)
    return {"result": result.content}

# Build the graph
workflow = StateGraph(state_schema=ReWOOState)
workflow.add_node("planner", get_plan)
workflow.add_node("tools", tool_execution)
workflow.add_node("solver", solve)

workflow.add_edge(START, "planner")
workflow.add_edge("planner", "tools")
workflow.add_conditional_edges(
    "tools",
    _route,
    {
        "tools": "tools", 
        "solver": "solver"
    }
)
workflow.add_edge("solver", END)

# Compile the graph
graph = workflow.compile()

# Example usage (uncomment to run)
# inputs = {
#     "task": "What is the hometown of the 2024 Australian Open winner?",
#     "messages": [("user", "What is the hometown of the 2024 Australian Open winner?")]
# }
# for output in graph.stream(inputs):
#     print(output)