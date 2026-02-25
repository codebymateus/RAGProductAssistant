"""
Ingest H&M products from CSV into ChromaDB.

Run this script once (or re-run to refresh the vector store):
    python src/ingest.py
"""

import sys
from pathlib import Path

# Allow imports from the project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from src.config import (
    CSV_FILE,
    CHROMA_DIR,
    CHROMA_COLLECTION_NAME,
    EMBEDDING_MODEL,
)

load_dotenv()

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_str(value) -> str:
    """Return a clean string, replacing NaN / None with an empty string."""
    if pd.isna(value):
        return ""
    return str(value).strip()


def _build_document(row: pd.Series) -> Document:
    """Convert a CSV row into a LangChain Document."""
    name = _safe_str(row["productName"])
    category = _safe_str(row["mainCatCode"]).replace("_", " ")
    price = _safe_str(row["price"])
    color = _safe_str(row["colorName"])
    new_arrival = str(row.get("newArrival", "")).strip().upper() == "TRUE"
    details = _safe_str(row["details"])
    url = _safe_str(row["url"])
    product_id = _safe_str(row["productId"])

    page_content = (
        f"Product: {name}\n"
        f"Category: {category}\n"
        f"Price: ${price}\n"
        f"Color: {color}\n"
        f"New Arrival: {'Yes' if new_arrival else 'No'}\n"
        f"Details: {details}"
    )

    metadata = {
        "product_id": product_id,
        "product_name": name,
        "url": url,
        "price": float(price) if price else 0.0,
        "color": color,
        "new_arrival": new_arrival,
        "category": category,
    }

    return Document(page_content=page_content, metadata=metadata)


# ---------------------------------------------------------------------------
# Main ingest logic
# ---------------------------------------------------------------------------

def ingest(force: bool = False) -> None:
    """Load the CSV, embed every product, and persist to ChromaDB.

    Args:
        force: If True, drop any existing collection and re-ingest from scratch.
    """
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)

    # Check if the collection already exists and has data
    if CHROMA_DIR.exists() and not force:
        existing = Chroma(
            collection_name=CHROMA_COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=str(CHROMA_DIR),
        )
        count = existing._collection.count()
        if count > 0:
            print(
                f"Vector store already contains {count:,} products. "
                "Pass force=True (or run with --force) to re-ingest."
            )
            return

    print(f"Reading CSV: {CSV_FILE}")
    df = pd.read_csv(CSV_FILE, dtype=str)
    print(f"  Loaded {len(df):,} products.")

    print("Building documents...")
    documents = [_build_document(row) for _, row in df.iterrows()]

    print(f"Embedding and storing {len(documents):,} documents in ChromaDB...")
    print("  (This may take a few minutes on first run.)\n")

    # Embed and persist in one shot — LangChain batches the API calls automatically
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name=CHROMA_COLLECTION_NAME,
        persist_directory=str(CHROMA_DIR),
    )

    print(f"\nDone! {len(documents):,} products stored in '{CHROMA_DIR}'.")


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    ingest(force=force_flag)
