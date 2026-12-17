import hashlib
import time

from pathlib import Path
from pinecone import ServerlessSpec
from langchain_pinecone import PineconeVectorStore

from config import (
    get_pinecone_client,
    get_embeddings,
    INDEX_NAME,
    NAMESPACE,
    CLOUD,
    REGION
)

from ingestion.pdf_loader import load_pdf
from ingestion.text_splitter import split_documents


def ensure_index():

    pc = get_pinecone_client()

    dimension = len(
        get_embeddings().embed_query("test")
    )

    if not pc.has_index(INDEX_NAME):

        pc.create_index(
            name=INDEX_NAME,
            dimension=dimension,
            metric="cosine",
            spec=ServerlessSpec(
                cloud=CLOUD,
                region=REGION
            )
        )

    for _ in range(60):

        details = pc.describe_index(INDEX_NAME)

        if details.dimension != dimension:

            raise ValueError(
                "Pinecone index dimension does not "
                "match the embedding model."
            )

        if details.status["ready"]:
            return

        time.sleep(2)

    raise TimeoutError("Pinecone index is not ready")


def get_vectorstore():

    pc = get_pinecone_client()

    return PineconeVectorStore(
        index=pc.Index(INDEX_NAME),
        embedding=get_embeddings(),
        namespace=NAMESPACE
    )


def ingest_pdf(file_path):

    file_path = Path(file_path)

    documents = load_pdf(file_path)

    if not documents:
        raise ValueError("No extractable PDF text found")

    chunks = split_documents(documents)

    file_hash = hashlib.sha256(
        file_path.read_bytes()
    ).hexdigest()

    ids = []

    for i, chunk in enumerate(chunks):

        chunk.metadata["file_hash"] = file_hash

        chunk_id = (
            f"{file_path.name}:{file_hash}:{i}"
        )

        ids.append(
            hashlib.sha256(
                chunk_id.encode()
            ).hexdigest()
        )

    vectorstore = get_vectorstore()

    vectorstore.add_documents(
        documents=chunks,
        ids=ids
    )

    return len(chunks)