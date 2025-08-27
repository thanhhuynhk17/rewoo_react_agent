import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Set default values if not found (but don't override if already set)
if not os.environ.get("TAVILY_API_KEY"):
    os.environ["TAVILY_API_KEY"] = "your_tavily_api_key"

if not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = "your_openai_api_key"

if not os.environ.get("OPENAI_BASE_URL"):
    os.environ["OPENAI_BASE_URL"] = "your_base_url"
