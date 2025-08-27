import getpass
import os
import re
from typing import Annotated, List, Sequence, TypedDict
from langchain_core.messages import BaseMessage, SystemMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langgraph.graph import END, StateGraph, START
from langgraph.graph.message import add_messages

from dotenv import load_dotenv
# Load environment variables from .env file
load_dotenv()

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

# Define tools for the ReAct agent
tavily_search = TavilySearch()

@tool
def llm_reason(input: str):
    """Use the LLM for general reasoning or world knowledge."""
    return model.invoke(input).content

react_tools = [tavily_search, llm_reason]
react_tools_by_name = {tool.name: tool for tool in react_tools}
model_with_tools = model.bind_tools(react_tools)

# Define the ReAct agent as a tool for ReWOO
@tool
def react_agent(plan_step: str):
    """ReAct agent that executes a plan step using available tools (tavily_search, llm_reason)."""
    system_content = f"""You are a ReAct agent tasked with executing the following plan step: 
{plan_step}

Reason step by step to complete this step. Use the tools (tavily_search or llm_reason) when needed. If you can answer directly, do so. Output your final thought or tool result."""
    system_msg = SystemMessage(content=system_content)
    response = model_with_tools.invoke([system_msg])
    
    # Handle tool calls if present
    if response.tool_calls:
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            tool_result = react_tools_by_name[tool_name].invoke(tool_args)
            return tool_result
    return response.content

# ReWOO's only tool is the ReAct agent
rewoo_tools = [react_agent]
rewoo_tools_by_name = {tool.name: tool for tool in rewoo_tools}
rewoo_model = model.bind_tools(rewoo_tools)

# Planner prompt (ReWOO, modified to use react_agent as the only tool)
planner_prompt = """For the following task, create a step-by-step plan to solve the problem. For each plan, indicate \
that the react_agent tool will be used with the specific plan step as input. Store the evidence in a \
variable #E that can be called by later steps. (Plan, #E1, Plan, #E2, Plan, ...)

Tool:
(1) react_agent[plan_step]: A ReAct agent that executes the given plan step using its own reasoning or tools \
(tavily_search for web searches, llm_reason for general reasoning). The input should be a clear instruction or query \
for the ReAct agent to process.

For example,
Task: Find the capital city of France.
Plan: Use the ReAct agent to determine the capital city of France. #E1 = react_agent[What is the capital city of France?]
Plan: Confirm the result is correct. #E2 = react_agent[Is #E1 the correct capital city of France?]

Begin! 
Describe your plans with rich details. Each Plan should be followed by only one #E.

Task: {task}"""

# Planner chain and node
planner_template = ChatPromptTemplate.from_template(planner_prompt)
planner = planner_template | model

def get_plan(state: ReWOOState):
    task = state["task"]
    result = planner.invoke({"task": task})
    regex_pattern = r"Plan:\s*(.+)\s*(#E\d+)\s*=\s*(\w+)\s*\[([^\]]+)\]"
    matches = re.findall(regex_pattern, result.content)
    return {"plan_string": result.content, "steps": matches}

# ReWOO agent node (orchestrates using react_agent as the only tool)
def rewoo_agent(state: ReWOOState):
    plan_string = state["plan_string"]
    system_content = f"""You are a ReWOO agent that orchestrates task-solving using a step-by-step plan. 
Your only tool is the ReAct agent, which you call to execute each plan step. 
Current plan: 
{plan_string}

Follow the plan step by step. For each step, call the react_agent tool with the appropriate input. 
If you have enough information to solve the task, output the final thought without tool calls."""
    system_msg = SystemMessage(content=system_content)
    response = rewoo_model.invoke([system_msg] + state["messages"])
    return {"messages": [response]}

# Tool node (handles calls to react_agent)
def tool_node(state: ReWOOState):
    outputs = []
    last_message = state["messages"][-1]
    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        tool_result = rewoo_tools_by_name[tool_name].invoke(tool_args)
        outputs.append(
            ToolMessage(
                content=str(tool_result),
                name=tool_name,
                tool_call_id=tool_call["id"],
            )
        )
    return {"messages": outputs}

# Conditional edge: decide if to continue or solve
def should_continue(state: ReWOOState):
    last_message = state["messages"][-1]
    if last_message.tool_calls:
        return "tools"
    else:
        return "solve"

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
workflow.add_node("rewoo_agent", rewoo_agent)
workflow.add_node("tools", tool_node)
workflow.add_node("solve", solve)

workflow.add_edge(START, "planner")
workflow.add_edge("planner", "rewoo_agent")
workflow.add_conditional_edges(
    "rewoo_agent",
    should_continue,
    {"tools": "tools", "solve": "solve"}
)
workflow.add_edge("tools", "rewoo_agent")
workflow.add_edge("solve", END)

# Compile the graph
graph = workflow.compile()

# Example usage (uncomment to run)
# inputs = {
#     "task": "What is the hometown of the 2024 Australian Open winner?",
#     "messages": [("user", "What is the hometown of the 2024 Australian Open winner?")]
# }
# for output in graph.stream(inputs):
#     print(output)