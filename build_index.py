"""
Step 2: Cut the documents into chunks, embed them, and save them in Chroma.
This step uses LangChain.

- Reads data/docs.json (made by fetch_irs.py)
- Turns each page into a LangChain Document, with its URL and title as metadata
- Splits the Documents into chunks (the metadata is copied to every chunk)
- Puts the page title and tax year at the top of each chunk, so a chunk like
  "Single $15,750" still says it comes from Publication 501 for tax year 2025
- Embeds the chunks with a free Hugging Face model and saves them in Chroma

Chroma is a free, open source vector database. Here it runs inside Python and
saves to the data/chroma/ folder, so there is no server to start.

You only need to run this again if you change sources.txt or the settings below.
Run:  uv run build_index.py
"""

import json
import re
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

DOCS_FILE = Path("data/docs.json")
CHROMA_DIR = "data/chroma"
COLLECTION = "irs_tax"

# A small, free embedding model that is much better at search than all-MiniLM-L6-v2.
# If you change it, run build_index.py again.
EMBED_MODEL = "BAAI/bge-small-en-v1.5"

CHUNK_SIZE = 1200     # characters per chunk (about 200 words)
CHUNK_OVERLAP = 200   # characters shared between neighbor chunks, so ideas aren't cut in half


def get_embeddings():
    """The same embedding model must be used here and in ask.py."""
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL, encode_kwargs={"normalize_embeddings": True})


def make_chunks():
    pages = json.loads(DOCS_FILE.read_text())
    documents = [
        Document(page_content=p["text"], metadata={"url": p["url"], "title": p["title"]})
        for p in pages
    ]

    # Tries to split on paragraphs first, then lines, then sentences, then words
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(documents)

    for chunk in chunks:
        year = find_tax_year(chunk.metadata["title"])
        chunk.metadata["tax_year"] = year  # e.g. "2026", or "unknown"
        chunk.page_content = f"{chunk.metadata['title']} (tax year: {year})\n{chunk.page_content}"
    return chunks


def find_tax_year(title):
    """Guess the tax year from a title like "Publication 17 (2025)" or
    "IRS releases tax inflation adjustments for tax year 2026"."""
    match = re.search(r"tax year (20\d\d)", title, re.IGNORECASE) or re.search(r"\b(20\d\d)\b", title)
    return match.group(1) if match else "unknown"


def main():
    chunks = make_chunks()
    print(f"Made {len(chunks)} chunks")

    embeddings = get_embeddings()

    # Start fresh each time, so old chunks don't pile up
    Chroma(collection_name=COLLECTION, persist_directory=CHROMA_DIR,
           embedding_function=embeddings).delete_collection()

    store = Chroma.from_documents(
        chunks,
        embedding=embeddings,
        collection_name=COLLECTION,
        persist_directory=CHROMA_DIR,
        collection_metadata={"hnsw:space": "cosine"},
    )
    print(f"Saved {len(store.get()['ids'])} chunks to Chroma in {CHROMA_DIR}/")


if __name__ == "__main__":
    main()
