from search import (
    bm25_search,
    vector_search_qdrant,
    hybrid_search,
    metadata
)

import pandas as pd
import time
import json
from pathlib import Path


test_queries = [
    {
        "query": "A young apprentice discovers a hidden world of magic",
        "expected_genres": ["Fantasy", "High fantasy"],
        "description": "Plot and character development"
    },
    {
        "query": "Dragons and ancient magical kingdoms",
        "expected_genres": ["Fantasy", "High fantasy"],
        "description": "Distinctive fantasy keywords"
    },
    {
        "query": "A school where students learn to use magic",
        "expected_genres": ["Fantasy", "Juvenile fantasy"],
        "description": "Setting"
    },
    {
        "query": "Magical creatures living secretly in a modern city",
        "expected_genres": ["Urban fantasy", "Fantasy"],
        "description": "Genre and setting"
    },
    {
        "query": "An adventure involving steam-powered machines and airships",
        "expected_genres": ["Steampunk"],
        "description": "Specific subgenre"
    },
    {
        "query": "Humans establishing a colony on another planet",
        "expected_genres": ["Science Fiction"],
        "description": "Science fiction premise"
    },
    {
        "query": "A society where memories are controlled by the government",
        "expected_genres": [
            "Dystopia",
            "Utopian and dystopian fiction",
            "Science Fiction"
        ],
        "description": "Conceptual similarity"
    },
    {
        "query": "Traveling through time to change historical events",
        "expected_genres": ["Time travel", "Science Fiction"],
        "description": "Combined concepts"
    },
    {
        "query": "A coming-of-age story about friendship and self-discovery",
        "expected_genres": [
            "Bildungsroman",
            "Coming of age",
            "Young adult literature"
        ],
        "description": "Abstract themes"
    },
    {
        "query": "Two people from rival families fall in love",
        "expected_genres": ["Romance novel"],
        "description": "Character relationships"
    },
    {
        "query": "Life in England during the Tudor dynasty",
        "expected_genres": ["Historical fiction", "Historical novel"],
        "description": "Historical setting"
    },
    {
        "query": "Explorers discover an island unknown to civilization",
        "expected_genres": [
            "Adventure novel",
            "Adventure",
            "Lost World"
        ],
        "description": "Adventure premise"
    },
    {
        "query": "A humorous critique of government and bureaucracy",
        "expected_genres": ["Satire", "Comedy", "Humour"],
        "description": "Tone and theme"
    },
    {
        "query": "The personal experiences of someone growing up in poverty",
        "expected_genres": ["Memoir", "Autobiography"],
        "description": "Personal narrative"
    },
    {
        "query": "Bilbo Baggins",
        "expected_genres": ["Fantasy", "High fantasy"],
        "description": "Exact character name"
    }
]

available_genres = set(metadata["genres"].explode())

for test in test_queries:
    for genre in test["expected_genres"]:
        assert genre in available_genres, f"Unknown genre: {genre}"

print(f"Validated {len(test_queries)} test queries.")

# Cache vector search candidates
cache_path = Path("vector_cache.json")

if cache_path.exists():
    with cache_path.open("r", encoding="utf-8") as f:
        vector_cache = json.load(f)

    print(f"Loaded cached results for {len(vector_cache)} queries.")
else:
    vector_cache = {}

for i, test in enumerate(test_queries, start=1):
    query = test["query"]

    # Skip queries that are already cached
    if query in vector_cache:
        continue

    vector_cache[query] = vector_search_qdrant(
        query,
        limit=100
    )

    # Save after each successful retrieval
    with cache_path.open("w", encoding="utf-8") as f:
        json.dump(vector_cache, f, ensure_ascii=False, indent=2)

    print(
        f"[{i}/{len(test_queries)}] "
        f"Retrieved {len(vector_cache[query])} candidates: {query}"
    )

    time.sleep(15)

print(f"\nCached vector results for {len(vector_cache)} queries.")

def pure_vector(query):
    """Return the top five unique books using vector search."""
    results = []
    seen_books = set()

    for result in vector_cache[query]:
        book_id = result["book_id"]

        if book_id in seen_books:
            continue

        seen_books.add(book_id)
        results.append(result)

        if len(results) >= 5:
            break

    return results


def pure_bm25(query):
    """Return the top five unique books using BM25."""
    return bm25_search(query, limit=5)

strategies = {
    "Pure Vector": pure_vector,
    "Pure BM25": pure_bm25
}

for a in [0.3, 0.5, 0.7]:
    strategies[f"Hybrid alpha={a}"] = (
        lambda q, alpha=a: hybrid_search(
            q,
            alpha=alpha,
            limit=5,
            vector_results=vector_cache[q]
        )
    )

def evaluate_search_strategy(
    search_func,
    test_queries,
    strategy_name,
    k=5
):
    """Evaluate retrieval using genre matching as a proxy for relevance."""

    results = {
        "strategy": strategy_name,
        "success_count": 0,
        "total": len(test_queries),
        "details": []
    }

    for test in test_queries:
        query = test["query"]

        expected_genres = {
            genre.lower()
            for genre in test["expected_genres"]
        }

        search_results = search_func(query)
        top_k = search_results[:k]

        matches = []

        for result in top_k:
            result_genres = {
                genre.lower()
                for genre in result["genres"]
            }

            match = bool(expected_genres & result_genres)
            matches.append(match)

        success = any(matches)
        precision = sum(matches) / k

        if success:
            results["success_count"] += 1

        results["details"].append({
            "query": query,
            "expected_genres": test["expected_genres"],
            "top_title": top_k[0]["title"] if top_k else None,
            "top_genres": top_k[0]["genres"] if top_k else [],
            "genre_hit_at_k": success,
            "genre_precision_at_k": precision,
            "retrieved_titles": [r["title"] for r in top_k]
        })

    results["proxy_success_rate"] = (
        results["success_count"] / results["total"]
    )

    results["mean_genre_precision"] = (
        sum(
            d["genre_precision_at_k"]
            for d in results["details"]
        ) / results["total"]
    )

    return results

evaluation_results = []
evaluation_details = []

for name, search_func in strategies.items():
    result = evaluate_search_strategy(
        search_func,
        test_queries,
        name,
        k=5
    )

    evaluation_results.append({
        "strategy": name,
        "genre_hit_at_5": result["proxy_success_rate"],
        "genre_precision_at_5": result["mean_genre_precision"]
    })

    for detail in result["details"]:
        evaluation_details.append({
            "strategy": name,
            **detail
        })


# Summarize results
summary_df = pd.DataFrame(evaluation_results)

summary_df = summary_df.sort_values(
    "genre_precision_at_5",
    ascending=False
)

print("\nSearch Strategy Comparison:")
print(summary_df.to_string(index=False))


# Save results for further analysis
summary_df.to_csv("evaluation_summary.csv", index=False)

details_df = pd.DataFrame(evaluation_details)
details_df.to_csv("evaluation_details.csv", index=False)

query_comparison = details_df.pivot(
    index="query",
    columns="strategy",
    values="genre_precision_at_k"
)

query_comparison = query_comparison[
    [
        "Pure Vector",
        "Hybrid alpha=0.3",
        "Hybrid alpha=0.5",
        "Hybrid alpha=0.7",
        "Pure BM25"
    ]
]

print("\nPerformance by Query:")
print(query_comparison.to_string())

def measure_latency(search_func, query, iterations=3):
    """Measure average query latency in milliseconds."""
    times = []

    for _ in range(iterations):
        start = time.perf_counter()

        search_func(query)

        elapsed = (time.perf_counter() - start) * 1000
        times.append(elapsed)

    return sum(times) / len(times)

def uncached_vector_search(query):
    candidates = vector_search_qdrant(query, limit=100)

    results = []
    seen_books = set()

    for result in candidates:
        book_id = result["book_id"]

        if book_id in seen_books:
            continue

        seen_books.add(book_id)
        results.append(result)

        if len(results) >= 5:
            break

    return results

latency_strategies = {
    "Pure BM25": pure_bm25,
    "Pure Vector": uncached_vector_search,
    "Hybrid alpha=0.3": lambda q: hybrid_search(
        q, alpha=0.3, limit=5
    ),
    "Hybrid alpha=0.5": lambda q: hybrid_search(
        q, alpha=0.5, limit=5
    ),
    "Hybrid alpha=0.7": lambda q: hybrid_search(
        q, alpha=0.7, limit=5
    )
}

query = "A young apprentice discovers a hidden world of magic"

latency_results = []

for name, search_func in latency_strategies.items():
    latency = measure_latency(search_func, query)

    latency_results.append({
        "strategy": name,
        "average_latency_ms": latency
    })

latency_df = pd.DataFrame(latency_results)

print("\nAverage Query Latency:")
print(latency_df.round(2).to_string(index=False))

comparison_df = summary_df.merge(
    latency_df,
    on="strategy"
)

print("\nFinal Search Strategy Comparison:")
print(comparison_df.round(3).to_string(index=False))

comparison_df.to_csv(
    "evaluation_summary.csv",
    index=False
)