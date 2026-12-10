
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_chroma import Chroma
from langchain_groq import ChatGroq

from dotenv import load_dotenv
from pathlib import Path

import os
import chromadb


# ==========================================
# 1. LOAD ENVIRONMENT VARIABLES
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

required_variables = [
    "GROQ_API_KEY",
    "CHROMA_API_KEY",
    "CHROMA_TENANT",
    "CHROMA_DATABASE"
]

for variable in required_variables:
    if not os.getenv(variable):
        raise ValueError(f"{variable} is missing from .env")


# ==========================================
# 2. LOAD PDF
# ==========================================

# ==========================================
# 2. LOAD MULTIPLE PDFs
# ==========================================

DATA_DIR = BASE_DIR / "data"

pdf_files = sorted(DATA_DIR.glob("*.pdf"))

if len(pdf_files) == 0:
    raise FileNotFoundError(
        "No PDFs found inside the data folder!"
    )

documents = []

print("\nLoading PDFs...")

for pdf_path in pdf_files:

    print("\nLoading:", pdf_path.name)

    loader = PyPDFLoader(str(pdf_path))

    pages = loader.load()

    if not pages or not any(
        page.page_content.strip() for page in pages
    ):
        raise ValueError(
            f"No content extracted from {pdf_path.name}"
        )

    # Store the PDF filename in metadata
    for page in pages:
        page.metadata["file_name"] = pdf_path.name

    # Combine pages from all PDFs
    documents.extend(pages)

    print("PDF loaded successfully!")
    print("Total pages:", len(pages))


print("\nAll PDFs loaded successfully!")

print("Total PDFs:", len(pdf_files))
print("Total combined pages:", len(documents))
# ==========================================
# 3. SPLIT DOCUMENT
# ==========================================

print("\nSplitting document...")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = text_splitter.split_documents(documents)

if not chunks:
    raise ValueError("No text chunks were generated.")

print("Total chunks:", len(chunks))


# ==========================================
# 4. CREATE EMBEDDING MODEL
# ==========================================

print("\nLoading embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# ==========================================
# 5. CONNECT TO CHROMA CLOUD
# ==========================================

print("\nConnecting to Chroma Cloud...")

client = chromadb.CloudClient(
    api_key=os.getenv("CHROMA_API_KEY"),
    tenant=os.getenv("CHROMA_TENANT"),
    database=os.getenv("CHROMA_DATABASE")
)

print("Connected to Chroma Cloud!")


# ==========================================
# 6. CREATE VECTOR STORE
# ==========================================

collection_name = "pdf_reader_chatbot"

vectorstore = Chroma(
    client=client,
    collection_name=collection_name,
    embedding_function=embeddings
)


# ==========================================
# 7. INDEX DOCUMENT
# ==========================================

print("\nIndexing PDF...")

# IMPORTANT:
# This collection is dedicated to this chatbot.
# Delete its existing records before indexing
# the current PDF.

existing_data = vectorstore.get()

existing_ids = existing_data["ids"]

if existing_ids:
    print("Removing old indexed chunks...")
    vectorstore.delete(ids=existing_ids)

# Add the newly processed chunks

vectorstore.add_documents(
    documents=chunks
)

print("Indexing completed successfully!")


# ==========================================
# 8. CREATE RETRIEVER
# ==========================================

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 5}
)


# ==========================================
# 9. PROMPT TEMPLATE
# ==========================================

prompt = ChatPromptTemplate.from_template(
    """
    You are an intelligent PDF assistant.

    Your task is to answer questions based on the
    information retrieved from the uploaded PDF.

    Instructions:

    1. Use only the provided context.
    2. Do not invent information.
    3. If the context does not contain the answer,
       say that the information was not found in the PDF.
    4. Give clear and detailed explanations.
    5. Mention relevant page numbers when possible.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """
)


# ==========================================
# 10. FORMAT RETRIEVED DOCUMENTS
# ==========================================

def format_docs(docs):

    formatted_docs = []

    for doc in docs:

        # PyPDFLoader stores page numbers starting from 0.
        # Convert them into human-readable page numbers.

        page_number = doc.metadata.get("page", -1) + 1

        formatted_docs.append(
            f"""
            Page: {page_number}

            Content:
            {doc.page_content}
            """
        )

    return "\n\n".join(formatted_docs)


# ==========================================
# 11. INITIALIZE GROQ LLM
# ==========================================

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)


# ==========================================
# 12. CREATE LCEL CHAIN
# ==========================================

chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)


# ==========================================
# 13. INTERACTIVE CHATBOT
# ==========================================

print("\n" + "=" * 50)
print("             PDF READER BOT")
print("=" * 50)

print("PDF:", pdf_files[0].name)
print("Ask questions about your PDF.")
print("Type 'exit' to close the chatbot.")

print("=" * 50 + "\n")


while True:

    question = input("You: ").strip()

    if question.lower() in ["exit", "quit", "bye"]:
        print("\nChatbot: Goodbye!")
        break

    if not question:
        continue

    try:

        print("\nThinking...\n")

        response = chain.invoke(question)

        print("Chatbot:", response)

        print("\n" + "=" * 60 + "\n")

    except Exception as e:

        print("Error:", e)
