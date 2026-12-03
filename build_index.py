from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import numpy as np
import pandas as pd


# Load embeddings and metadata
embeddings = np.load("chunk_embeddings.npy")
metadata = pd.read_csv("chunk_metadata.csv")

metadata["genres"] = metadata["genres"].str.split("|")

EMBEDDING_DIM = embeddings.shape[1]


# Validate embeddings and metadata
if len(embeddings) != len(metadata):
    raise ValueError("Embedding and metadata counts differ.")

if not metadata["chunk_id"].is_unique:
    raise ValueError("Duplicate chunk IDs detected.")

if not np.isfinite(embeddings).all():
    raise ValueError("Embeddings contain invalid values.")


# Connect to Qdrant
client = QdrantClient(host="localhost", port=6333)
collection_name = "book_chunks"


# Create collection
if not client.collection_exists(collection_name):
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=EMBEDDING_DIM,
            distance=Distance.COSINE
        )
    )
    print(f"Created collection: {collection_name}")
else:
    raise ValueError(f"Collection '{collection_name}' already exists.")


# Create points
points = []

for idx, chunk in enumerate(metadata.to_dict("records")):
    point = PointStruct(
        id=idx,
        vector=embeddings[idx].tolist(),
        payload={
            "chunk_id": chunk["chunk_id"],
            "book_id": int(chunk["book_id"]),
            "chunk_index": int(chunk["chunk_index"]),
            "title": chunk["title"],
            "author": chunk["author"],
            "publication_year": int(chunk["publication_year"]),
            "genres": chunk["genres"],
            "summary_word_count": int(chunk["summary_word_count"]),
            "chunk_word_count": int(chunk["chunk_word_count"]),
            "content_preview": chunk["text"][:200]
        }
    )

    points.append(point)


# Upload points in batches
batch_size = 500

for i in range(0, len(points), batch_size):
    batch = points[i:i + batch_size]

    client.upsert(
        collection_name=collection_name,
        points=batch,
        wait=True
    )

    print(f"Uploaded {min(i + batch_size, len(points)):,}/{len(points):,} points")


# Verify database contents
point_count = client.count(
    collection_name=collection_name,
    exact=True
).count

if point_count != len(embeddings):
    raise ValueError("Database point count does not match embedding count.")


print(f"\nSetup complete!")
print(f"Collection: {collection_name}")
print(f"Total points: {point_count:,}")
print(f"Embedding dimension: {EMBEDDING_DIM}")