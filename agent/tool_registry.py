# Built-in tools

from tools.builtin.arxiv_search import arxiv_tool
from tools.builtin.tavily_search import tavily_tool
from tools.builtin.wikipedia_search import wikipedia_tool


# Custom tools

from tools.custom.information_extraction import information_extraction
from tools.custom.keyword_search import keyword_search
from tools.custom.semantic_search import semantic_search
from tools.custom.summarization import summarization


# Built-in tool collection

builtin_tools = [
    arxiv_tool,
    tavily_tool,
    wikipedia_tool
]


# Custom tool collection

custom_tools = [
    information_extraction,
    keyword_search,
    semantic_search,
    summarization
]


# Combine all tools

all_tools = builtin_tools + custom_tools


# Independent testing

if __name__ == "__main__":

    print("Total registered tools:", len(all_tools))

    for tool in all_tools:
        print("\nTool Name:", tool.name)
        print("Description:", tool.description)