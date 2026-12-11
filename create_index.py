
from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv
from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

pc = Pinecone(
    api_key=os.getenv("PINECONE_API_KEY")
)

index_name = "pdf-reader-chatbot"

if not pc.has_index(index_name):

    pc.create_index(
        name=index_name,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )

    print("Index created successfully!")

else:
    print("Index already exists!")

# Verify index configuration
index_info = pc.describe_index(index_name)

print("Index name:", index_info.name)
print("Dimension:", index_info.dimension)
print("Metric:", index_info.metric)
print("Host:", index_info.host)
