# agent.py
from typing import List, Dict, Any, TypedDict, Annotated
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import create_react_agent
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langchain_tavily import TavilySearch

# Connect to multi MCP servers
from langchain_mcp_adapters.client import MultiServerMCPClient
mcp_client = MultiServerMCPClient({
    "geoda": {
        "url": "http://localhost:2025/mcp", 
        "transport": "streamable_http"
    },
    "minio": {
        "url": "http://localhost:8090/mcp", 
        "transport": "streamable_http"
    },
    "graphiti": {
        "url": "http://10.222.2.97:7000/sse", 
        "transport": "sse"
    }
})

# Define tools
@tool
def calculator(expression: str) -> str:
    """Calculate the result of a mathematical expression."""
    try:
        result = eval(expression)
        return str(result)
    except:
        return "Error: Invalid expression"

@tool
def get_weather(location: str) -> str:
    """Get weather information for a location."""
    return f"Weather in {location}: 72°F, sunny"

# Define the state
class AgentState(TypedDict):
    messages: Annotated[List[Dict[str, Any]], add_messages]
    task: str
    plan: str
    steps: List[Dict[str, Any]]
    current_step: int
    results: Dict[str, str]
    final_result: str

# Initialize LLM
import os
base_url = os.getenv("OPENAI_BASE_URL", "your_base_url")
llm = ChatOpenAI(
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


# Create ReAct agent for tool execution
tavily_search = TavilySearch()
tools = [tavily_search, calculator, get_weather]
react_agent = create_react_agent(
    llm,
    tools,
    checkpointer=MemorySaver()
)

# Define prompts
PLANNER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a task planner. Create a step-by-step plan to solve the given task.
Available tools: search, calculator, get_weather.

Format your response as:
1. tool:search, input:"query", reasoning:"why you need this search"
2. tool:calculator, input:"expression", reasoning:"why you need this calculation"
3. tool:get_weather, input:"location", reasoning:"why you need this weather info"

Keep it simple and focused on the task."""),
    ("human", "{task}")
])

SOLVER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a solver. Based on the plan and results, provide a comprehensive final answer.
Synthesize all information coherently."""),
    ("human", """Original task: {task}
Plan: {plan}
Results: {results}

Provide the final answer.""")
])

def planner_node(state: AgentState) -> Dict[str, Any]:
    """ReWOO planning node - creates plan without executing tools"""
    task = state["task"]
    
    planner_chain = PLANNER_PROMPT | llm
    plan_result = planner_chain.invoke({"task": task})
    
    # Parse plan into steps
    steps = []
    lines = plan_result.content.strip().split('\n')
    
    for line in lines:
        line = line.strip()
        if line.startswith(tuple(f"{i}." for i in range(1, 10))):
            # Parse step format
            parts = line.split('reasoning:"')
            if len(parts) == 2:
                reasoning = parts[1].rstrip('"')
                tool_part = parts[0]
                
                if "tool:" in tool_part and "input:" in tool_part:
                    tool_name = tool_part.split("tool:")[1].split(",")[0].strip()
                    tool_input = tool_part.split("input:")[1].split(",")[0].strip('" ')
                    
                    steps.append({
                        "tool": tool_name,
                        "input": tool_input,
                        "reasoning": reasoning
                    })
    
    return {
        "plan": plan_result.content,
        "steps": steps,
        "current_step": 0,
        "results": {}
    }

def executor_node(state: AgentState) -> Dict[str, Any]:
    """Execute current step using ReAct agent"""
    if state["current_step"] >= len(state["steps"]):
        return {"current_step": state["current_step"]}
    
    current_step = state["steps"][state["current_step"]]
    tool_name = current_step["tool"]
    tool_input = current_step["input"]
    
    # Execute with ReAct agent
    step_result = react_agent.invoke(
        {
            "messages": [
                ("human", f"Use the {tool_name} tool with input: {tool_input}")
            ]
        },
        {"recursion_limit": 10}
    )
    
    # Get tool result from last message
    last_message = step_result["messages"][-1]
    if isinstance(last_message, dict):
        result = last_message.get("content", "")
    else:
        result = str(last_message)
    
    # Update results
    new_results = state["results"].copy()
    new_results[f"step_{state['current_step']}"] = result
    
    return {
        "results": new_results,
        "current_step": state["current_step"] + 1
    }

def should_continue(state: AgentState) -> str:
    """Determine if we should continue executing or go to solver"""
    if state["current_step"] < len(state["steps"]):
        return "continue"
    return "solve"

def solver_node(state: AgentState) -> Dict[str, Any]:
    """Generate final answer"""
    solver_chain = SOLVER_PROMPT | llm
    
    # Format results
    results_text = "\n".join([
        f"Step {i+1} ({step['tool']}): {state['results'][f'step_{i}']}"
        for i, step in enumerate(state["steps"])
    ])
    
    final_result = solver_chain.invoke({
        "task": state["task"],
        "plan": state["plan"],
        "results": results_text
    })
    
    return {
        "final_result": final_result.content,
        "messages": state["messages"] + [{"role": "assistant", "content": final_result.content}]
    }

# Build the graph
workflow = StateGraph(AgentState)

# Add nodes
workflow.add_node("planner", planner_node)
workflow.add_node("executor", executor_node)
workflow.add_node("solver", solver_node)

# Add edges
workflow.set_entry_point("planner")
workflow.add_edge("planner", "executor")
workflow.add_conditional_edges(
    "executor",
    should_continue,
    {
        "continue": "executor",
        "solve": "solver"
    }
)
workflow.add_edge("solver", END)

async def get_graph(workflow,*args):
    print("args: ", args)
    mcp_tools = await mcp_client.get_tools()

    # Compile the graph
    graph = workflow.compile()

# Export for LangGraph
__all__ = ["graph", "AgentState", "tools"]