import pandas as pd
import nltk
from nltk.tokenize import sent_tokenize
from cohere import ClientV2
from dotenv import load_dotenv
from pathlib import Path
import os
import time
import numpy as np

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)


def chunk_by_sentences(text, target_words=600, min_words=50):
    """
    Chunk text by grouping complete sentences.

    Args:
        text: Summary text to chunk
        target_words: Target words per chunk
        min_words: Minimum preferred words for the final chunk

    Returns:
        List of text chunks
    """
    sentences = sent_tokenize(text)
    chunks = []
    current_chunk = []
    current_count = 0

    for sentence in sentences:
        sentence_words = len(sentence.split())

        # Save current chunk if adding this sentence exceeds the target
        if current_count > 0 and current_count + sentence_words > target_words:
            chunks.append(" ".join(current_chunk))
            current_chunk = [sentence]
            current_count = sentence_words
        else:
            current_chunk.append(sentence)
            current_count += sentence_words

    # Preserve the final chunk
    if current_chunk:
        final_chunk = " ".join(current_chunk)

        # Merge a short final chunk with the previous chunk
        if chunks and current_count < min_words:
            chunks[-1] += " " + final_chunk
        else:
            chunks.append(final_chunk)

    return chunks


# Load the cleaned dataset
books = pd.read_csv("book_summaries.csv")
books["genres"] = books["genres"].str.split("|")


# Chunk book summaries
all_chunks = []
chunk_metadata = []

for book in books.to_dict("records"):
    chunks = chunk_by_sentences(book["summary"])

    for chunk_idx, chunk in enumerate(chunks):
        chunk_id = f"{book['book_id']}::chunk_{chunk_idx}"

        all_chunks.append(chunk)
        chunk_metadata.append({
            "chunk_id": chunk_id,
            "book_id": book["book_id"],
            "chunk_index": chunk_idx,
            "title": book["title"],
            "author": book["author"],
            "publication_year": book["publication_year"],
            "genres": book["genres"],
            "summary_word_count": book["summary_word_count"],
            "chunk_word_count": len(chunk.split())
        })


# Create lookup dictionaries
chunk_by_id = {
    m["chunk_id"]: m
    for m in chunk_metadata
}

text_by_id = {
    m["chunk_id"]: chunk
    for m, chunk in zip(chunk_metadata, all_chunks)
}


# Validate chunk counts and IDs
assert len(all_chunks) == len(chunk_metadata), "Chunk and metadata counts differ."
assert len(chunk_by_id) == len(all_chunks), "Duplicate chunk IDs detected."


# Reconstruct summaries from their chunks
chunks_df = pd.DataFrame(chunk_metadata)
chunks_df["text"] = all_chunks

reconstructed = (
    chunks_df.sort_values(["book_id", "chunk_index"])
    .groupby("book_id")["text"]
    .agg(" ".join)
)


# Verify that chunking preserves summary content, ignoring whitespace
original = books.set_index("book_id")["summary"]

original_normalized = original.str.replace(r"\s+", "", regex=True)
reconstructed_normalized = reconstructed.str.replace(r"\s+", "", regex=True)

assert original_normalized.sort_index().equals(
    reconstructed_normalized.sort_index()
), "Summary content changed during chunking."


# Report chunking results
print("All chunking validation checks passed.")
print(f"Total books: {len(books):,}")
print(f"Total chunks: {len(all_chunks):,}")
print(f"Average chunks per book: {len(all_chunks) / len(books):.1f}")

print("\nChunk word count distribution:")
print(chunks_df["chunk_word_count"].describe())

# Prevent accidental regeneration
if Path("chunk_embeddings.npy").exists():
    raise FileExistsError(
        "Embeddings already exist. Remove the existing file "
        "before regenerating embeddings."
    )

# Configure the Cohere client
load_dotenv()

api_key = os.getenv("COHERE_API_KEY")

if not api_key:
    raise ValueError("COHERE_API_KEY is missing.")

co = ClientV2(api_key=api_key)


# Configure embedding generation
model = "embed-v4.0"
batch_size = 96
wait_time = 60

checkpoint_path = Path("embeddings_checkpoint.npy")


# Load existing embeddings if resuming
if checkpoint_path.exists():
    all_embeddings = np.load(checkpoint_path).tolist()
    print(f"Resuming from {len(all_embeddings):,} embeddings.")
else:
    all_embeddings = []

start_idx = len(all_embeddings)
remaining_chunks = len(all_chunks) - start_idx

print(f"Total chunks: {len(all_chunks):,}")
print(f"Remaining chunks: {remaining_chunks:,}")


# Generate embeddings in batches
for start in range(start_idx, len(all_chunks), batch_size):
    end = min(start + batch_size, len(all_chunks))
    batch = all_chunks[start:end]

    try:
        response = co.embed(
            texts=batch,
            model=model,
            input_type="search_document",
            embedding_types=["float"],
            truncate="NONE"
        )

    except Exception as e:
        print(f"Embedding generation failed: {e}")
        print("Progress saved through the last successful batch.")
        raise

    batch_embeddings = response.embeddings.float_

    if len(batch_embeddings) != len(batch):
        raise ValueError("Batch embedding count does not match chunk count.")

    all_embeddings.extend(batch_embeddings)

    # Save progress safely
    temp_checkpoint = Path("embeddings_checkpoint.tmp.npy")

    np.save(
        temp_checkpoint,
        np.array(all_embeddings, dtype=np.float32)
    )

    temp_checkpoint.replace(checkpoint_path)

    print(f"Progress: {end:,}/{len(all_chunks):,} chunks")

    if end < len(all_chunks):
        time.sleep(wait_time)


# Validate embeddings
if len(all_embeddings) != len(all_chunks):
    raise ValueError("Embedding count does not match chunk count.")

embedding_dim = len(all_embeddings[0])

if any(len(e) != embedding_dim for e in all_embeddings):
    raise ValueError("Inconsistent embedding dimensions detected.")


# Save embeddings
embeddings_array = np.array(all_embeddings, dtype=np.float32)

if not np.isfinite(embeddings_array).all():
    raise ValueError("Embeddings contain NaN or infinite values.")

np.save("chunk_embeddings.npy", embeddings_array)


# Save chunk metadata
metadata_df = pd.DataFrame(chunk_metadata)
metadata_df["genres"] = metadata_df["genres"].str.join("|")
metadata_df["text"] = all_chunks

metadata_df.to_csv("chunk_metadata.csv", index=False)


# Remove checkpoint after successful completion
checkpoint_path.unlink(missing_ok=True)


# Report results
print(f"\nGenerated {len(all_embeddings):,} embeddings")
print(f"Embedding dimension: {embedding_dim}")
print(f"Embedding array shape: {embeddings_array.shape}")
print("Saved chunk_embeddings.npy and chunk_metadata.csv")