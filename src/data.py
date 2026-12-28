"""Data loading and text preprocessing for NewsLens."""

import pandas as pd
from datasets import load_dataset


def load_articles(
    n=30,
    seed=42,
    pattern=r"Arbeitsmarkt|Arbeitslos|Fachkräftemangel"
):
    """Load and select news articles."""

    dataset = load_dataset("community-datasets/gnad10")
    df = dataset["train"].to_pandas()

    articles = df[
        df["text"].str.contains(
            pattern,
            case=False,
            na=False
        )
    ]

    selected_articles = articles.sample(
        n=min(n, len(articles)),
        random_state=seed
    ).copy()

    print(f"Gefundene Artikel: {len(articles)}")
    print(f"Ausgewählte Artikel: {len(selected_articles)}")

    return selected_articles


def chunk_articles(articles, chunk_size=150, overlap=25):
    """Split articles into overlapping text passages."""

    # Input validation
    if not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk size or overlap")

    chunks = []

    for article_id, row in articles.iterrows():

        words = row["text"].split()

        for i, start in enumerate(
            range(0, len(words), chunk_size - overlap)
        ):
            passage = " ".join(
                words[start:start + chunk_size]
            )

            chunks.append({
                "source_id": f"A{article_id}-C{i}",
                "article_id": article_id,
                "text": passage
            })

            if start + chunk_size >= len(words):
                break

    chunk_df = pd.DataFrame(chunks)

    print(f"Erzeugte Textabschnitte: {len(chunk_df)}")

    if not chunk_df.empty:
        preview = chunk_df["text"].head(3)
        for index, passage in enumerate(preview, start=1):
            print(f"Chunk {index}-Vorschau: {passage[:150]}...")

    return chunk_df
