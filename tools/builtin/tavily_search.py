from langchain_tavily import TavilySearch
from dotenv import load_dotenv
from pathlib import Path
import os


# Load environment variables from project root
BASE_DIR = Path(__file__).resolve().parents[2]

load_dotenv(BASE_DIR / ".env")


# Retrieve API key
api_key = os.getenv("TAVILY_API_KEY")

if not api_key:
    raise ValueError("TAVILY_API_KEY is missing from .env")


# Initialize Tavily search tool
tavily_tool = TavilySearch(
    tavily_api_key=api_key,
    max_results=5,
    topic="general",
    search_depth="basic",
    include_answer=False,
    include_raw_content=False
)


# Test the tool independently
if __name__ == "__main__":

    query = input("Enter search query: ")

    result = tavily_tool.invoke({
        "query": query
    })

    print(result)