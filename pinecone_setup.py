"""Step 1: Pinecone index setup."""

import os
import time

from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

INDEX_NAME = "hybrid-search-lab"
DIMENSION = 1024  # matches Pinecone inference (multilingual-e5-large)
METRIC = "cosine"


def get_pinecone_client() -> Pinecone:
    api_key = os.getenv("PINECONE_API_KEY")
    if not api_key:
        raise ValueError("PINECONE_API_KEY not set in .env")
    return Pinecone(api_key=api_key)


def setup_index(pc: Pinecone):
    """Create the index if it doesn't exist, then return a reference to it."""
    existing = [idx.name for idx in pc.list_indexes()]

    if INDEX_NAME not in existing:
        print(f"Creating index '{INDEX_NAME}'...")
        pc.create_index(
            name=INDEX_NAME,
            dimension=DIMENSION,
            metric=METRIC,
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        # Wait for the index to be ready
        while not pc.describe_index(INDEX_NAME).status.get("ready"):
            print("  Waiting for index to be ready...")
            time.sleep(2)
        print(f"Index '{INDEX_NAME}' created and ready!")
    else:
        print(f"Index '{INDEX_NAME}' already exists.")

    return pc.Index(INDEX_NAME)


if __name__ == "__main__":
    pc = get_pinecone_client()
    index = setup_index(pc)
    stats = index.describe_index_stats()
    print(f"Index stats: {stats}")
