import os
import string

import numpy as np
import pandas as pd
from cohere import ClientV2
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue


# Configure Cohere
load_dotenv()
co = ClientV2(api_key=os.getenv("COHERE_API_KEY"))


# Connect to Qdrant
client = QdrantClient(host="localhost", port=6333)
collection_name = "book_chunks"


# Load chunk metadata and text
metadata = pd.read_csv("chunk_metadata.csv")
metadata["genres"] = metadata["genres"].str.split("|")

all_chunks = metadata["text"].tolist()
chunk_metadata = metadata.drop(columns="text").to_dict("records")


# Create lookup dictionaries
chunk_by_id = {
    m["chunk_id"]: m
    for m in chunk_metadata
}

text_by_id = {
    m["chunk_id"]: chunk
    for m, chunk in zip(chunk_metadata, all_chunks)
}

def simple_tokenize(text):
    """Basic tokenization for BM25."""
    text = text.lower()
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )
    return text.split()


# Build BM25 index
tokenized_chunks = [
    simple_tokenize(chunk)
    for chunk in all_chunks
]

bm25 = BM25Okapi(tokenized_chunks)


# Map BM25 indices to stable chunk IDs
idx_to_chunk_id = [
    m["chunk_id"]
    for m in chunk_metadata
]

def bm25_search(query_text, limit=5):
    """Search using BM25 keyword matching."""
    tokenized_query = simple_tokenize(query_text)
    scores = bm25.get_scores(tokenized_query)

    top_indices = scores.argsort()[::-1]

    results = []
    seen_books = set()

    for idx in top_indices:
        if scores[idx] <= 0:
            break

        chunk_id = idx_to_chunk_id[int(idx)]
        meta = chunk_by_id[chunk_id]
        book_id = meta["book_id"]

        if book_id in seen_books:
            continue

        seen_books.add(book_id)

        results.append({
            "chunk_id": chunk_id,
            "book_id": book_id,
            "title": meta["title"],
            "author": meta["author"],
            "genres": meta["genres"],
            "score": float(scores[idx])
        })

        if len(results) >= limit:
            break

    return results

def vector_search_qdrant(query_text, limit=10, genre_filter=None):
    """
    Search using vector similarity with optional genre filtering.
    """
    # Embed the search query
    response = co.embed(
        texts=[query_text],
        model="embed-v4.0",
        input_type="search_query",
        embedding_types=["float"],
        truncate="NONE"
    )

    query_embedding = response.embeddings.float_[0]

    # Configure optional genre filter
    query_filter = None

    if genre_filter:
        query_filter = Filter(
            must=[
                FieldCondition(
                    key="genres",
                    match=MatchValue(value=genre_filter)
                )
            ]
        )

    # Search Qdrant
    results = client.query_points(
        collection_name=collection_name,
        query=query_embedding,
        query_filter=query_filter,
        limit=limit,
        with_payload=True
    ).points

    # Format results
    formatted = []

    for point in results:
        formatted.append({
            "chunk_id": point.payload["chunk_id"],
            "book_id": point.payload["book_id"],
            "title": point.payload["title"],
            "author": point.payload["author"],
            "genres": point.payload["genres"],
            "similarity": float(point.score)
        })

    return formatted

def hybrid_search(
    query_text,
    alpha=0.25,
    limit=5,
    genre_filter=None,
    vector_results=None
):
    """
    Combine BM25 and vector search using weighted scoring.

    alpha controls the balance between keyword and semantic search.
    """
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between 0 and 1.")

    candidate_limit = 100

    # ---- BM25 component ----
    tokenized_query = simple_tokenize(query_text)
    bm25_scores = bm25.get_scores(tokenized_query)

    # Apply optional genre filter to BM25 candidates
    eligible_indices = [
        idx
        for idx, meta in enumerate(chunk_metadata)
        if not genre_filter or genre_filter in meta["genres"]
    ]

    if not eligible_indices:
        return []

    # Normalize BM25 scores
    eligible_scores = bm25_scores[eligible_indices]

    min_bm25 = float(eligible_scores.min())
    max_bm25 = float(eligible_scores.max())

    bm25_norm_by_id = {}

    for idx in eligible_indices:
        score = float(bm25_scores[idx])

        if max_bm25 > min_bm25:
            norm = (score - min_bm25) / (max_bm25 - min_bm25)
        else:
            norm = 0.0

        bm25_norm_by_id[idx_to_chunk_id[idx]] = norm

    # ---- Vector component ----
# ---- Vector component ----
    if vector_results is None:
        vector_results = vector_search_qdrant(
            query_text,
            limit=candidate_limit,
            genre_filter=genre_filter
        )

    vector_score_by_id = {}

    for r in vector_results:
        chunk_id = r["chunk_id"]

        # Convert cosine similarity from [-1, 1] to [0, 1]
        similarity = r["similarity"]
        normalized_score = (similarity + 1) / 2

        vector_score_by_id[chunk_id] = normalized_score

    # ---- Candidate set fusion ----
    top_bm25_indices = sorted(
        eligible_indices,
        key=lambda idx: bm25_scores[idx],
        reverse=True
    )[:candidate_limit]

    bm25_candidate_ids = {
        idx_to_chunk_id[idx]
        for idx in top_bm25_indices
        if bm25_scores[idx] > 0
    }

    vector_candidate_ids = set(vector_score_by_id.keys())

    candidate_ids = bm25_candidate_ids | vector_candidate_ids

    # ---- Weighted fusion ----
    hybrid_by_id = {}

    for chunk_id in candidate_ids:
        bm25_part = bm25_norm_by_id.get(chunk_id, 0.0)
        vec_part = vector_score_by_id.get(chunk_id, 0.0)

        hybrid_by_id[chunk_id] = (
            alpha * bm25_part +
            (1 - alpha) * vec_part
        )

    # ---- Rank results ----
    top_items = sorted(
        hybrid_by_id.items(),
        key=lambda x: (-x[1], x[0])
    )

    # ---- Return unique books ----
    final_results = []
    seen_books = set()

    for chunk_id, score in top_items:
        meta = chunk_by_id[chunk_id]
        text = text_by_id[chunk_id]
        book_id = meta["book_id"]

        if book_id in seen_books:
            continue

        seen_books.add(book_id)

        final_results.append({
            "chunk_id": chunk_id,
            "book_id": book_id,
            "title": meta["title"],
            "author": meta["author"],
            "publication_year": meta["publication_year"],
            "genres": meta["genres"],
            "content": text[:200] + "...",
            "hybrid_score": score,
            "bm25_component": bm25_norm_by_id.get(chunk_id, 0.0),
            "vector_component": vector_score_by_id.get(chunk_id, 0.0)
        })

        if len(final_results) >= limit:
            break

    return final_results

if __name__ == "__main__":
    query = "A young apprentice discovers a hidden world of magic"

    # Test BM25 search
    bm25_results = bm25_search(query, limit=5)

    print("\nTop 5 BM25 results:")

    for r in bm25_results:
        print(
            f"Score: {r['score']:.3f} - "
            f"{r['title']} by {r['author']}"
        )

    # Test vector search
    vector_results = vector_search_qdrant(query, limit=100)

    print("\nTop 5 vector search results:")

    seen_books = set()

    for r in vector_results:
        if r["book_id"] in seen_books:
            continue

        seen_books.add(r["book_id"])

        print(
            f"Similarity: {r['similarity']:.3f} - "
            f"{r['title']} by {r['author']}"
        )

        if len(seen_books) >= 5:
            break

    # Test hybrid search
    results = hybrid_search(
        query,
        alpha=0.5,
        limit=5,
        vector_results=vector_results
    )

    print("\nTop 5 hybrid search results:")

    for r in results:
        print(f"\nTitle: {r['title']}")
        print(f"Author: {r['author']}")
        print(f"Year: {r['publication_year']}")
        print(f"Genres: {', '.join(r['genres'])}")

        print(
            f"Hybrid score: {r['hybrid_score']:.3f} "
            f"(BM25: {r['bm25_component']:.3f}, "
            f"Vector: {r['vector_component']:.3f})"
        )

        print(f"Content: {r['content']}")