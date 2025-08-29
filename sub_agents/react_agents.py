from langchain_core.tools import tool
from langchain_tavily import TavilySearch
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import SystemMessage, ToolMessage, HumanMessage, AIMessage

from utilities.model_helpers import load_model

import os
from dotenv import load_dotenv
load_dotenv()

base_url = os.getenv("OPENAI_BASE_URL", None)
api_key = os.getenv("OPENAI_API_KEY", None)
model = load_model(base_url=base_url, api_key=api_key)

# Define tools for the ReAct agent
tavily_search = TavilySearch()

@tool
def llm_reason(input: str):
    """Use the LLM for general reasoning or world knowledge."""
    return model.invoke(input).content


# --- System Prompts ---
reasoning_prompt = """You are a reasoning agent.
- Purpose: Perform logical reasoning, consistency checks, and validation of evidence.
- Input: A natural language statement or reference to evidence.
- Output: A clear yes/no judgment with a brief explanation.
Be concise, structured, and rigorous in your reasoning.
"""

search_prompt = """You are an internet search agent.
- Purpose: Retrieve up-to-date or factual information from the web.
- Input: A natural language query.
- Output: A concise text answer with only the most relevant information.
If the answer is uncertain, say so explicitly.
"""

# ===================
# Agents description
# ===================
agents_desc = [
    {
        "name": "search_agent",
        "description": (
            "Useful for retrieving up-to-date or factual information from the internet.\n"
            "Takes a natural language query as input and returns a concise, relevant answer.\n"
            "Best used when external knowledge beyond the current context is required."
        )
    },
#     {
#         "name": "reasoning_agent",
#         "description": (
#             "Useful for logical reasoning, consistency checks, and validation of information.\n"
#             "Takes a statement or evidence as input and produces a structured, concise reasoning output.\n"
#             "Best used when critical thinking, inference, or verification is needed."
#         )
#     },
#     {
#         "name": "geoda_agent",
#         "description": (
# "your one-line spatial analyst agent, ask it to weight neighbors, map clusters, build lags, run spatial regressions, or just \"explore spatial patterns in my data,\" and it hands back the key stats and layers you need."
#         )
#     }
]
from utilities.logging_setup import logger

def format_agent_desc(agent_desc):
    lines = []
    for agent in agent_desc:
        lines.append(f"{agent['name']}:\n- {agent['description']}\n")
    return "\n".join(lines)

# --- Create ReAct Agents with system prompts ---
reasoning_agent = create_react_agent(
    model,
    [llm_reason],
    name="reasoning_agent",
    prompt=reasoning_prompt
)

from langgraph.graph import StateGraph, START, END
from langgraph.types import Command, interrupt


def post_hook(state):
    logger.debug(f"post_hook\n{state}")
    return Command(goto="pre_model_hook")

def prev_hook(state):
    logger.debug(f"prev_hook\n{state}")

search_agent = create_react_agent(
    model,
    [tavily_search],
    name="search_agent",
    prompt=search_prompt,
    pre_model_hook=prev_hook,
    post_model_hook=post_hook,
)
