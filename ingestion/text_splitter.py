from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)


def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        add_start_index=True
    )

    chunks = splitter.split_documents(
        documents
    )

    return chunks