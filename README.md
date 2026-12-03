# Book Summaries Dataset

## Overview

This dataset contains approximately 8,600 books across a range of genres, including fiction, nonfiction, science fiction, fantasy, mystery, biographies, and memoirs. Each record contains a book's title, author, publication year, genres, and plot summary.

The dataset has been cleaned and prepared for semantic search applications, including generating text embeddings, performing similarity searches, and filtering results using metadata.

## Data Source

The dataset is derived from the [CMU Book Summary Dataset](https://www.cs.cmu.edu/~dbamman/booksummaries.html), created by David Bamman and Noah A. Smith.

The original dataset contains 16,559 books, with plot summaries extracted from Wikipedia and metadata obtained from Freebase.

## Dataset Structure

The cleaned dataset is stored in `book_summaries.csv`. Each row represents a single book.

| Column | Data Type | Description |
|---|---|---|
| `book_id` | Integer | Unique identifier assigned to each book |
| `title` | String | Title of the book |
| `author` | String | Author of the book |
| `publication_year` | Integer | Publication year |
| `genres` | String | Pipe-separated list of genres |
| `summary_word_count` | Integer | Number of whitespace-separated words in the book summary |
| `summary` | String | Summary of the book's content or plot |

Books can belong to multiple genres. Genre labels are separated by a pipe (`|`) character.

## Data Cleaning

The following steps were applied to the original dataset:

- Removed Wikipedia and Freebase identifiers.
- Extracted genre names from the original JSON dictionaries.
- Removed records with missing authors, publication years, or genres.
- Standardized publication dates to integer years.
- Corrected the publication year of *The Wizard of London* from 1005 to 2005.
- Removed leading and trailing whitespace from summaries.
- Removed summaries containing fewer than 50 or more than 2,000 words.
- Removed duplicate title-author combinations, retaining the longer summary.
- Sorted records alphabetically by title and author.
- Assigned a unique integer identifier to each book.
- Converted genre lists into pipe-separated strings for CSV compatibility.

All genre categories from the remaining records were retained.

## Loading the Dataset

The dataset can be loaded using pandas:

```python
import pandas as pd

books = pd.read_csv("book_summaries.csv")
```

To convert the genre strings into lists:

```python
books["genres"] = books["genres"].str.split("|")
```

## Intended Use

This dataset is intended for educational projects involving:

- Text embeddings
- Semantic search
- Vector databases
- Similarity-based book recommendations
- Metadata filtering
- Natural language processing

The `summary` column provides the primary text for generating embeddings, while the remaining columns provide metadata for filtering and displaying search results.

## Known Limitations

- The original dataset was released in 2013 and does not contain recent publications.
- Summaries may reveal major plot details and endings.
- Some summaries may contain mature or sensitive content.
- Genre labels are not standardized and may overlap.
- Some summaries may contain residual Wikipedia formatting.
- Historical publication years may be approximate.
- Removing records with missing metadata and unusually short or long summaries may introduce selection bias.

## License and Attribution
This dataset is a modified version of the [CMU Book Summary Dataset](https://www.cs.cmu.edu/~dbamman/booksummaries.html), created by David Bamman and Noah A. Smith.

The original dataset contains book summaries obtained from Wikipedia and book metadata obtained from Freebase.

Dataquest cleaned and reformatted the original dataset for educational use. The modifications are documented in the Data Cleaning section above.

Both the original dataset and this modified version are distributed under the [Creative Commons Attribution-ShareAlike 3.0 United States License (CC BY-SA 3.0 US)](https://creativecommons.org/licenses/by-sa/3.0/us).

Original dataset: https://www.cs.cmu.edu/~dbamman/booksummaries.html

Original dataset contact: David Bamman (dbamman@cs.cmu.edu).