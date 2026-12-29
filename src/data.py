"""Load and preprocess German news articles for NewsLens."""

import pandas as pd
from datasets import load_dataset


def load_articles(
    n: int = 30,
    seed: int = 42,
    pattern: str = r"Arbeitsmarkt|Arbeitslos|Fachkräftemangel",
) -> pd.DataFrame:
    """Load and reproducibly sample articles matching a text pattern.

    Args:
        n: Maximum number of articles to return.
        seed: Random seed used for reproducible sampling.
        pattern: Regular expression applied to article text.

    Returns:
        A copy of the selected article rows.
    """

    dataset = load_dataset("community-datasets/gnad10")
    df = dataset["train"].to_pandas()

    articles = df[
        df["text"].str.contains(
            pattern,
            case=False,
            na=False,
        )
    ]

    selected_articles = articles.sample(
        n=min(n, len(articles)),
        random_state=seed,
    ).copy()

    print(f"Articles found: {len(articles)}")
    print(f"Articles selected: {len(selected_articles)}")

    return selected_articles


def chunk_articles(
    articles: pd.DataFrame,
    chunk_size: int = 150,
    overlap: int = 25,
) -> pd.DataFrame:
    """Split articles into overlapping word-based text passages.

    Args:
        articles: Article rows containing a ``text`` column.
        chunk_size: Maximum number of words in each passage.
        overlap: Number of words shared by consecutive passages.

    Returns:
        A DataFrame containing source identifiers, article identifiers, and text.

    Raises:
        ValueError: If overlap or chunk size makes chunking impossible.
    """

    # The overlap must leave at least one new word in every step.
    if not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk size or overlap")

    chunks: list[dict[str, object]] = []

    for article_id, row in articles.iterrows():
        words = row["text"].split()

        for i, start in enumerate(
            range(0, len(words), chunk_size - overlap)
        ):
            passage = " ".join(words[start:start + chunk_size])

            chunks.append({
                "source_id": f"A{article_id}-C{i}",
                "article_id": article_id,
                "text": passage,
            })

            if start + chunk_size >= len(words):
                break

    chunk_df = pd.DataFrame(chunks)

    print(f"Text chunks created: {len(chunk_df)}")

    if not chunk_df.empty:
        preview = chunk_df["text"].head(3)
        for index, passage in enumerate(preview, start=1):
            print(f"Chunk {index} preview: {passage[:150]}...")

    return chunk_df
