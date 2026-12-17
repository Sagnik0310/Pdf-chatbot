from pathlib import Path

from pypdf import PdfReader
from langchain_core.documents import Document

from config import DATA_DIR


def load_pdf(file_path):

    file_path = Path(file_path)

    reader = PdfReader(file_path)

    documents = []

    for page_number, page in enumerate(
        reader.pages, start=1
    ):

        text = page.extract_text() or ""

        if not text.strip():
            continue

        document = Document(
            page_content=text,
            metadata={
                "source": file_path.name,
                "page": page_number
            }
        )

        documents.append(document)

    return documents


def load_all_pdfs():

    documents = []

    pdf_files = sorted(DATA_DIR.glob("*.pdf"))

    for pdf_file in pdf_files:

        documents.extend(
            load_pdf(pdf_file)
        )

    return documents