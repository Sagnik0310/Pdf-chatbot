import os
from pathlib import Path
from functools import lru_cache
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

load_dotenv(BASE_DIR / ".env")


@lru_cache(maxsize=1)
def get_embeddings():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


@lru_cache(maxsize=1)
def get_vectorstore():

    return PineconeVectorStore(
        index_name=os.environ["PINECONE_INDEX_NAME"],
        embedding=get_embeddings(),
        namespace=os.getenv("PINECONE_NAMESPACE", "")
    )


@lru_cache(maxsize=1)
def get_llm():

    return ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0.1,
        max_tokens=1024
    )