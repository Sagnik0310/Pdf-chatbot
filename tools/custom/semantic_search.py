
from pathlib import Path
from langchain_core.tools import tool
from config import get_vectorstore

@tool
def semantic_search(query: str, k: int = 5) -> str:
    """Search uploaded PDF documents based on semantic
    meaning and retrieve relevant information."""

    vectorstore = get_vectorstore()

    documents = vectorstore.similarity_search(
        query=query,
        k=max(1, min(k, 10))
    )

    if not documents:
        return "No relevant information found."

    results = []

    for i, doc in enumerate(documents, start=1):

        source = Path(
            doc.metadata.get("source", "Unknown")
        ).name

        page = doc.metadata.get("page")

        page = page + 1 if isinstance(page, int) else "Unknown"

        results.append(
            f"Result {i}\n"
            f"Source: {source}\n"
            f"Page: {page}\n"
            f"Content: {doc.page_content}"
        )

    return "\n\n".join(results)

# Independent testing
if __name__ == "__main__":

    query = input("Enter semantic search query: ")

    result = semantic_search.invoke({
        "query": query,
        "k": 5
    })

    print(result)