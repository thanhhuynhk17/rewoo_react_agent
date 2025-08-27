import re
from typing import List, Dict, Any
from typing_extensions import TypedDict
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langgraph.graph import END, StateGraph, START
from langgraph.prebuilt import create_react_agent
from langchain_core.tools import tool
import os
import getpass

# Define the graph state
class ReWOO(TypedDict):
    task: str
    plan_string: str
    steps: List
    results: dict
    result: str

# Set API keys if not already set
def _set_if_undefined(var: str):
    if not os.environ.get(var):
        os.environ[var] = getpass.getpass(f"Please enter your {var}: ")

_set_if_undefined("OPENAI_API_KEY")
_set_if_undefined("TAVILY_API_KEY")

# Initialize components
base_url = os.getenv("OPENAI_BASE_URL", "your_base_url")
model = ChatOpenAI(
    model="qwen3-30b-a3b",
    base_url=base_url,
    api_key=os.getenv("OPENAI_API_KEY", "dummy_key"),
    temperature=0.6,
    top_p=0.95,
    extra_body={
        "top_k": 20, 
        "min_p": 0.0,
    },
    streaming=True,
)

# Define tools for the ReAct agent
search_tool = TavilySearch()

@tool
def llm_tool(input: str):
    """Use the LLM for general reasoning or world knowledge."""
    return model.invoke(input).content

@tool
def calculator(expression: str) -> str:
    """Calculate mathematical expressions."""
    try:
        # Safe evaluation for basic math
        result = eval(expression)
        return str(result)
    except:
        return "Error: Invalid expression"

react_tools = [search_tool, llm_tool, calculator]

# ReAct prompt (customized for plan steps)
react_prompt = PromptTemplate.from_template(
    """You are a ReAct agent tasked with executing the following plan step: {input}

You have access to the following tools:
{tools}

Use the following format:
Plan Step: the input plan step you must execute
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original plan step

Begin!

Plan Step: {input}
{agent_scratchpad}"""
)

# Define the ReAct agent as the only tool for ReWOO
@tool
def react_agent(plan_step: str):
    """ReAct agent that executes a plan step using available tools (search, llm_tool, calculator)."""
    react_graph = create_react_agent(model, react_tools, prompt=react_prompt)
    input_messages = {"messages": [{"role": "user", "content": plan_step}]}
    result = react_graph.invoke(input_messages)
    final_message = result["messages"][-1]
    return final_message.content

# ReWOO's only tool is the ReAct agent
rewoo_tools = [react_agent]
rewoo_tools_by_name = {tool.name: tool for tool in rewoo_tools}
rewoo_model = model.bind_tools(rewoo_tools)

# Define the prompt for the planner (uses only react_agent)
prompt = """For the following task, create a step-by-step plan to solve the problem. 
Your only tool is react_agent, which internally uses tools like search, llm_tool, and calculator.

Create a plan where each step specifies:
1. The instruction to pass to react_agent
2. Why this step is needed

Format as:
Plan: [your reasoning]
#E1 = react_agent[plan_step]
Plan: [your reasoning based on #E1]
#E2 = react_agent[plan_step with #E1 substitution]

For example,
Task: Find the capital city of France.
Plan: Determine the capital city of France using the ReAct agent.
#E1 = react_agent[What is the capital city of France?]
Plan: Confirm the result is correct using the ReAct agent.
#E2 = react_agent[Is #E1 the correct capital city of France?]

Task: {task}"""

prompt_template = ChatPromptTemplate.from_messages([("user", prompt)])

# Planner function - creates plan only
def get_plan(state: ReWOO):
    task = state["task"]
    result = rewoo_model.invoke(prompt_template.format(task=task))
    
    # Parse plan into steps
    matches = re.findall(r"Plan:\s*(.+)\s*(#E\d+)\s*=\s*(\w+)\s*\[([^\]]+)\]", result.content)
    return {"steps": matches, "plan_string": result.content}

# Helper function to get current task
def _get_current_task(state: ReWOO):
    if "results" not in state or state["results"] is None:
        return 1
    if len(state["results"]) == len(state["steps"]):
        return None
    else:
        return len(state["results"]) + 1

# Tool execution function - delegates to ReAct agent
def tool_execution(state: ReWOO):
    """Execute current step using ReAct agent"""
    _step = _get_current_task(state)
    if _step is None:
        return {}
    
    _, step_name, tool_name, tool_input = state["steps"][_step - 1]
    _results = (state["results"] or {}) if "results" in state else {}
    
    # Replace variables with actual values from previous results
    for k, v in _results.items():
        tool_input = tool_input.replace(k, v)
    
    # Execute with ReAct agent
    result = rewoo_tools_by_name[tool_name].invoke({"plan_step": tool_input})
    
    # Store the result with step name
    _results[step_name] = str(result)
    return {"results": _results}

# Solver function
solve_prompt = """Solve the following task based on the plan and results.

Plan: {plan}

Results: {results}

Task: {task}

Provide the final answer based on all the collected information."""

def solve(state: ReWOO):
    plan = state["plan_string"]
    
    # Format results for solver
    results_text = "\n".join([
        f"{step_name}: {state['results'][step_name]}"  # Fix: Use state["results"] instead of _results
        for _, step_name, _, _ in state["steps"]
        if step_name in state.get("results", {})
    ])
    
    prompt = solve_prompt.format(
        plan=plan, 
        results=results_text, 
        task=state["task"]
    )
    
    result = model.invoke(prompt)
    return {"result": result.content}

# Define the graph
def _route(state):
    _step = _get_current_task(state)
    if _step is None:
        return "solve"
    else:
        return "tool"

# Build the graph
graph = StateGraph(ReWOO)
graph.add_node("plan", get_plan)
graph.add_node("tool", tool_execution)
graph.add_node("solve", solve)

# Add edges
graph.add_edge(START, "plan")
graph.add_edge("plan", "tool")
graph.add_conditional_edges(
    "tool",
    _route,
    {
        "solve": "solve",
        "tool": "tool"
    }
)
graph.add_edge("solve", END)

# Compile the graph
app = graph.compile()

# Export for langgraph.json compatibility
__all__ = ["app", "ReWOO"]

# Example usage (uncomment to run)
# inputs = {
#     "task": "Calculate the square root of 16 and confirm the result.",
#     "results": {},
#     "messages": []
# }
# result = app.invoke(inputs)
# print(result["result"])