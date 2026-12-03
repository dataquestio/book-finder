import pandas as pd
import json
import csv


# Load the dataset
columns = [
    "wikipedia_id",
    "freebase_id",
    "title",
    "author",
    "publication_date",
    "genres",
    "summary"
]

books = pd.read_csv(
    "booksummaries.txt",
    sep="\t",
    header=None,
    names=columns,
    quoting=csv.QUOTE_NONE
)

original_count = len(books)

# Remove unnecessary columns
books = books.drop(columns=["wikipedia_id", "freebase_id"])


# Clean genres
def parse_genres(value):
    if pd.isna(value):
        return []
    return list(json.loads(value).values())


books["genres"] = books["genres"].apply(parse_genres)

# Remove books without genre information
books = books[books["genres"].str.len() > 0].copy()


# Clean publication years
books["publication_year"] = pd.to_numeric(
    books["publication_date"].str[:4],
    errors="coerce"
)

# Remove books with missing authors or publication years
books = books.dropna(subset=["publication_year", "author"]).copy()
books["publication_year"] = books["publication_year"].astype(int)
books = books.drop(columns=["publication_date"])

# Correct an incorrect publication year
books.loc[
    (books["title"] == "The Wizard of London") &
    (books["author"] == "Mercedes Lackey"),
    "publication_year"
] = 2005


# Clean summaries
books["summary"] = books["summary"].str.strip()
books["summary_word_count"] = books["summary"].str.split().str.len()

# Keep summaries between 50 and 2,000 words
books = books[books["summary_word_count"].between(50, 2000)].copy()


# Remove duplicate books, keeping the longer summary
books = (
    books.sort_values("summary_word_count", ascending=False)
    .drop_duplicates(subset=["title", "author"])
    .copy()
)

# Remove summaries containing Wikipedia table markup
table_mask = books["summary"].str.contains(
    r"\|----|\|\}|\{\|",
    regex=True
)

books = books[~table_mask].copy()

# Finalize the dataset
books = books.sort_values(["title", "author"]).reset_index(drop=True)
books["book_id"] = books.index + 1

books = books[
    [
        "book_id",
        "title",
        "author",
        "publication_year",
        "genres",
        "summary_word_count",
        "summary"
    ]
]


# Verify the cleaned dataset
print(f"Original records: {original_count:,}")
print(f"Removed records: {original_count - len(books):,}")
print(f"Remaining records: {len(books):,}")
print(f"Percentage retained: {len(books) / original_count:.1%}")

print("\nDataset information:")
books.info()

print("\nFirst three records:")
print(books.head(3))


books["genres"] = books["genres"].str.join("|")

books.to_csv("book_summaries.csv", index=False)