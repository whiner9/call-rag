# app/deps.py
from typing import List

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from app.main import (
    QDRANT_URL,
    QDRANT_COLLECTION,
    embed_texts,  # если хочешь, можно тоже перенести сюда реализацию позже
)

qdrant_client: QdrantClient | None = None

def init_qdrant_client() -> QdrantClient:
    global qdrant_client
    if qdrant_client is None:
        qdrant_client = QdrantClient(url=QDRANT_URL)
        # при желании тут же ensure_collection
    return qdrant_client