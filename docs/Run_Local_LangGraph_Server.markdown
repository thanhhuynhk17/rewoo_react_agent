# Run a Local LangGraph Server

This guide provides step-by-step instructions for running a LangGraph application locally.

## Prerequisites

Ensure you have the following:
- Python >= 3.11
- A LangSmith API key (for debugging and monitoring)
- A code editor and terminal

## 1. Install the LangGraph CLI

Install the LangGraph CLI with in-memory storage support:

```bash
pip install --upgrade "langgraph-cli[inmem]"
```

## 2. Create a LangGraph App 🌱

Create a new LangGraph application using the `new-langgraph-project-python` template, which provides a single-node application you can customize:

```bash
langgraph new path/to/your/app --template new-langgraph-project-python
```

### Additional Templates
Run `langgraph new` without a template to access an interactive menu of available templates.

## 3. Install Dependencies

Navigate to your app’s root directory and install dependencies in `edit` mode to reflect local changes:

```bash
cd path/to/your/app
pip install -e .
```

## 4. Create a `.env` File

Copy the `.env.example` file in your app’s root directory to a new `.env` file and add your API keys:

```bash
LANGSMITH_API_KEY=lsv2...
```

## 5. Launch LangGraph Server 🚀

Start the LangGraph API server locally in in-memory mode (suitable for development and testing):

```bash
langgraph dev
```

### Sample Output
```
>    Ready!
>
>    - API: http://localhost:2024/
>
>    - Docs: http://localhost:2024/docs
>
>    - LangGraph Studio Web UI: https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024
```

**Note**: For production, deploy with a persistent storage backend. See [Deployment options](#) for details.

## 6. Test in LangGraph Studio

Use LangGraph Studio to visualize, interact with, and debug your application. Access it via the URL provided in the `langgraph dev` output:

```
https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024
```

For custom host/port, update the `baseUrl` parameter.

### Safari Compatibility
Safari may have issues connecting to localhost. Use the `--tunnel` flag to create a secure tunnel:

```bash
langgraph dev --tunnel
```

## 7. Test the API

### Install the LangGraph Python SDK
```bash
pip install langgraph-sdk
```

### Send a Message (Async)
Test the API with an asynchronous Python script:

```python
from langgraph_sdk import get_client
import asyncio

client = get_client(url="http://localhost:2024")

async def main():
    async for chunk in client.runs.stream(
        None,  # Threadless run
        "agent",  # Assistant name, defined in langgraph.json
        input={
            "messages": [{
                "role": "human",
                "content": "What is LangGraph?"
            }]
        }
    ):
        print(f"Receiving new event of type: {chunk.event}...")
        print(chunk.data)
        print("\n\n")

asyncio.run(main())
```

### Send a Message (Sync)
Alternatively, use a synchronous Python script:

```python
from langgraph_sdk import get_sync_client

client = get_sync_client(url="http://localhost:2024")

for chunk in client.runs.stream(
    None,  # Threadless run
    "agent",  # Assistant name, defined in langgraph.json
    input={
        "messages": [{
            "role": "human",
            "content": "What is LangGraph?"
        }]
    },
    stream_mode="messages-tuple"
):
    print(f"Receiving new event of type: {chunk.event}...")
    print(chunk.data)
    print("\n\n")
```

### Send a Message (cURL)
Test the API using a cURL command:

```bash
curl -s --request POST \
    --url "http://localhost:2024/runs/stream" \
    --header 'Content-Type: application/json' \
    --data '{
        "assistant_id": "agent",
        "input": {