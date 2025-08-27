# Reasoning without Observation (ReWOO)

In ReWOO, Xu et al. propose an agent architecture that combines a multi-step planner with variable substitution to enhance tool usage efficiency. This approach improves upon the ReACT-style agent architecture in the following ways:

1. **Reduced Token Consumption and Execution Time**: ReWOO generates the full chain of tools used in a single pass, unlike ReACT, which requires multiple LLM calls with redundant prefixes (system prompt and previous steps are provided for each reasoning step).
2. **Simplified Fine-Tuning**: The planning data does not depend on tool outputs, allowing models to be fine-tuned without invoking tools (in theory).

## ReWOO Workflow

ReWOO consists of three main modules:

1. **🧠 Planner**: Generates a plan in the format:
   ```
   Plan: <reasoning>
   #E1 = Tool[argument for tool]
   Plan: <reasoning>
   #E2 = Tool[argument for tool with #E1 variable substitution]
   ...
   ```
2. **Worker**: Executes the specified tool with the provided arguments.
3. **🧠 Solver**: Generates the final answer for the task based on tool observations.

Modules marked with 🧠 rely on LLM calls. ReWOO avoids redundant planner LLM calls through variable substitution, improving efficiency.

## Example Implementation

Below is an example implementation of ReWOO using LangGraph, with a Tavily search engine tool and an LLM for reasoning.

### Setup

Install the required packages and configure API keys:

```bash
pip install -U langgraph langchain_community langchain_openai tavily-python
```

```python
import getpass
import os

def _set_if_undefined(var: str):
    if not os.environ.get(var):
        os.environ[var] = getpass.getpass(f"{var}=")

_set_if_undefined("TAVILY_API_KEY")
_set_if_undefined("OPENAI_API_KEY")
```

For improved debugging and monitoring, consider using **LangSmith** to track LangGraph project performance. Sign up at [LangSmith](https://smith.langchain.com/) to leverage trace data for testing and optimization.

### Define Graph State

The graph state is a shared dictionary updated by each node. It includes the task, plan, steps, results, and final result.

```python
from typing import List
from typing_extensions import TypedDict

class ReWOO(TypedDict):
    task: str
    plan_string: str
    steps: List
    results: dict
    result: str
```

### Planner

The planner prompts an LLM to create a step-by-step plan with tool calls and variable substitutions (e.g., `#E{0-9}+`). The example uses two tools:
1. **Google**: A search engine tool (Tavily in this case) for retrieving succinct information.
2. **LLM**: A pretrained LLM for reasoning with general knowledge.

```python
from langchain_openai import ChatOpenAI

model = ChatOpenAI(model="gpt-4o")

prompt = """For the following task, make plans that can solve the problem step by step. For each plan, indicate which external tool together with tool input to retrieve evidence. You can store the evidence into a variable #E that can be called by later tools. (Plan, #E1, Plan, #E2, Plan, ...)

Tools can be one of the following:
(1) Google[input]: Worker that searches results from Google. Useful when you need to find short and succinct answers about a specific topic. The input should be a search query.
(2) LLM[input]: A pretrained LLM like yourself. Useful when you need to act with general world knowledge and common sense. Prioritize it when you are confident in solving the problem yourself. Input can be any instruction.

For example,
Task: Thomas, Toby, and Rebecca worked a total of 157 hours in one week. Thomas worked x hours. Toby worked 10 hours less than twice what Thomas worked, and Rebecca worked 8 hours less than Toby. How many hours did Rebecca work?
Plan: Given Thomas worked x hours, translate the problem into algebraic expressions and solve with Wolfram Alpha. #E1 = WolframAlpha[Solve x + (2x − 10) + ((2x − 10) − 8) = 157]
Plan: Find out the number of hours Thomas worked. #E2 = LLM[What is x, given #E1]
Plan: Calculate the number of hours Rebecca worked. #E3 = Calculator[(2 * #E2 − 10) − 8]

Begin! 
Describe your plans with rich details. Each Plan should be followed by only one #E.

Task: {task}"""
```

#### Planner Node

The `get_plan` node processes the task and generates a plan with steps and variable substitutions.

```python
import re
from langchain_core.prompts import ChatPromptTemplate

regex_pattern = r"Plan:\s*(.+)\s*(#E\d+)\s*=\s*(\w+)\s*\[([^\]]+)\]"
prompt_template = ChatPromptTemplate.from_messages([("user", prompt)])
planner = prompt_template | model

def get_plan(state: ReWOO):
    task = state["task"]
    result = planner.invoke({"task": task})
    matches = re.findall(regex_pattern, result.content)
    return {"steps": matches, "plan_string": result.content}
```

### Executor

The executor runs the tools in sequence based on the planner’s steps.

```python
from langchain_community.tools.tavily_search import TavilySearchResults

search = TavilySearchResults()

def _get_current_task(state: ReWOO):
    if "results" not in state or state["results"] is None:
        return 1
    if len(state["results"]) == len(state["steps"]):
        return None
    else:
        return len(state["results"]) + 1

def tool_execution(state: ReWOO):
    """Worker node that executes the tools of a given plan."""
    _step = _get_current_task(state)
    _, step_name, tool, tool_input = state["steps"][_step - 1]
    _results = (state["results"] or {}) if "results" in state else {}
    for k, v in _results.items():
        tool_input = tool_input.replace(k, v)
    if tool == "Google":
        result = search.invoke(tool_input)
    elif tool == "LLM":
        result = model.invoke(tool_input)
    else:
        raise ValueError
    _results[step_name] = str(result)
    return {"results": _results}
```

### Solver

The solver compiles the plan and tool outputs to generate the final response.

```python
solve_prompt = """Solve the following task or problem. To solve the problem, we have made step-by-step Plan and retrieved corresponding Evidence to each Plan. Use them with caution since long evidence might contain irrelevant information.

{plan}

Now solve the question or task according to provided Evidence above. Respond with the answer directly with no extra words.

Task: {task}
Response:"""

def solve(state: ReWOO):
    plan = ""
    for _plan, step_name, tool, tool_input in state["steps"]:
        _results = (state["results"] or {}) if "results" in state else {}
        for k, v in _results.items():
            tool_input = tool_input.replace(k, v)
            step_name = step_name.replace(k, v)
        plan += f"Plan: {_plan}\n{step_name} = {tool}[{tool_input}]"
    prompt = solve_prompt.format(plan=plan, task=state["task"])
    result = model.invoke(prompt)
    return {"result": result.content}
```

### Define Graph

The workflow is defined as a `StateGraph` with nodes for the planner, executor, and solver.

```python
from langgraph.graph import END, StateGraph, START

graph = StateGraph(ReWOO)
graph.add_node("plan", get_plan)
graph.add_node("tool", tool_execution)
graph.add_node("solve", solve)
graph.add_edge("plan", "tool")
graph.add_edge("solve", END)
graph.add_conditional_edges("tool", _route)
graph.add_edge(START, "plan")

app = graph.compile()
```

### Example Usage

For the task "What is the exact hometown of the 2024 Men's Australian Open winner?":

```python
task = "what is the exact hometown of the 2024 mens australian open winner"
for s in app.stream({"task": task}):
    print(s)
    print("---")
```

**Output**:
The final result is `San Candido, Italy`.

## Limitations

1. **Context Dependency**: The planner’s effectiveness relies on sufficient environmental context. Few-shot prompting or fine-tuning can mitigate this.
2. **Sequential Execution**: Tools are executed sequentially, so total execution time depends on the sum of all tool calls, not just the longest-running task.