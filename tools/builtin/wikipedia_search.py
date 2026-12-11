from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper


wikipedia_tool = WikipediaQueryRun(
    api_wrapper=WikipediaAPIWrapper(
        top_k_results=3,
        doc_content_chars_max=4000,
        lang="en"
    )
)


# Test the tool independently
if __name__ == "__main__":

    query = input("Enter topic: ")

    result = wikipedia_tool.invoke(query)

    print(result)