from langchain_community.tools import ArxivQueryRun
from langchain_community.utilities import ArxivAPIWrapper


arxiv_tool = ArxivQueryRun(
    api_wrapper=ArxivAPIWrapper(
        top_k_results=3,
        doc_content_chars_max=5000
    )
)


# Test the tool independently
if __name__ == "__main__":

    query = input("Enter research topic: ")

    result = arxiv_tool.invoke(query)

    print(result)