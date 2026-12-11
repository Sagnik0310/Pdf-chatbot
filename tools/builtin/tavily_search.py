from langchain_tavily import TavilySearch
from dotenv import load_dotenv

load_dotenv()


tavily_tool = TavilySearch(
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