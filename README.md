
# ReWOO Agent with LangGraph

This repository implements a Reasoning without Observation (ReWOO) agent using LangGraph. The ReWOO architecture combines a multi-step planner with variable substitution to enhance tool usage efficiency, improving upon traditional ReACT-style agent architectures.

## Overview

```.env
TAVILY_API_KEY=
OPENAI_BASE_URL=
OPENAI_API_KEY=
```

use the following command:
```bash
BG_JOB_ISOLATED_LOOPS=true langgraph dev --host localhost
```

The ReWOO agent consists of three main components:
1. **Planner**: Generates a step-by-step plan with tool calls and variable substitutions
2. **Executor**: Executes the specified tools with provided arguments
3. **Solver**: Generates the final answer based on tool observations

## Features

- Reduced token consumption and execution time through single-pass planning
- Variable substitution for efficient tool usage
- Multi-tool support (Google search and LLM reasoning)
- LangGraph-based implementation for easy deployment and extension

## Installation

```bash
pip install -r requirements.txt
```

## Setup

1. Set your API keys in a `.env` file or as environment variables:
   ```bash
   TAVILY_API_KEY=your_tavily_api_key
   OPENAI_API_KEY=your_openai_api_key
   OPENAI_BASE_URL=your_base_url
   ```

2. Or run the configuration script:
   ```python
   python config.py
   ```

## Usage

```python
from rewoo_agent import app

task = "What is the exact hometown of the 2024 Men's Australian Open winner?"
result = app.invoke({"task": task})
print(result["result"])
```

## Architecture

The ReWOO agent follows this workflow:
1. **Planning Phase**: The planner creates a plan with steps and variable references
2. **Execution Phase**: Tools are executed in sequence based on the plan
3. **Solving Phase**: The solver generates the final answer using all evidence

## Example Output

For the task "What is the exact hometown of the 2024 Men's Australian Open winner?", the agent will:
1. Create a plan with steps to find the winner and their hometown
2. Execute search tools to gather information
3. Generate the final answer
