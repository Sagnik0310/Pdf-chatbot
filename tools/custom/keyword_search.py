
import re
from pypdf import PdfReader
from langchain_core.tools import tool

from config import DATA_DIR

@tool
def keyword_search(keyword: str) -> str:
    """Search for an exact keyword or phrase across
    all uploaded PDF documents."""

    keyword = keyword.strip()

    if not keyword:
        return "Please provide a valid keyword."

    pdf_files = list(DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        return "No PDF documents found."

    results = []
    max_results = 15

    pattern = re.compile(
        r"(?<!\w)" + re.escape(keyword) + r"(?!\w)",
        re.IGNORECASE
    )

    for pdf_file in pdf_files:

        reader = PdfReader(pdf_file)

        for page_number, page in enumerate(
            reader.pages, start=1
        ):

            text = page.extract_text() or ""

            text = " ".join(text.split())

            matches = list(pattern.finditer(text))

            for match in matches:

                start = max(0, match.start() - 150)
                end = min(len(text), match.end() + 150)

                snippet = text[start:end]

                results.append(
                    f"File: {pdf_file.name}\n"
                    f"Page: {page_number}\n"
                    f"Matching text: ...{snippet}..."
                )

                if len(results) >= max_results:

                    return "\n\n".join(results)

    if not results:
        return f"No matches found for '{keyword}'."

    return "\n\n".join(results)

# Independent testing
if __name__ == "__main__":

    keyword = input("Enter keyword: ")

    result = keyword_search.invoke({
        "keyword": keyword
    })

    print(result)