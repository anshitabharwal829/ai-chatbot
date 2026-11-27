"""Read a PDF, text or Markdown file, split it into chunks, embed them and store them in Chroma.

Usage: python ingest.py [file.pdf notes.md ...]   (default: sample.pdf)
"""
import hashlib
import sys
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config
from rag import get_vectorstore


SUPPORTED = (".pdf", ".txt", ".md")


def load_pages(file_path, suffix):
    if suffix not in SUPPORTED:
        raise ValueError(f"Unsupported file type '{suffix}'. Use PDF, TXT or MD.")
    if suffix == ".pdf":
        return PyPDFLoader(str(file_path)).load()
    return [Document(Path(file_path).read_text(encoding="utf-8-sig", errors="replace"))]


def ingest_file(file_path, source_name=None, store=None):
    """Index one file and return the number of chunks.

    Re-ingesting a file with the same name replaces its old chunks, so the
    store never fills up with duplicates.
    """
    source = source_name or Path(file_path).name
    pages = load_pages(file_path, Path(source).suffix.lower())

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    chunks = [c for c in splitter.split_documents(pages) if c.page_content.strip()]
    if not chunks:
        raise ValueError(f"No text found in {source}. Scanned PDFs need OCR first.")

    ids = []
    for index, chunk in enumerate(chunks):
        chunk.metadata["source"] = source
        key = f"{source}|{index}|{chunk.page_content}"
        ids.append(hashlib.sha256(key.encode()).hexdigest())

    store = store or get_vectorstore()
    old_ids = store.get(where={"source": source})["ids"]
    # Add first, delete after: if embedding fails, the old index survives.
    store.add_documents(chunks, ids=ids)
    stale = list(set(old_ids) - set(ids))
    if stale:
        store.delete(ids=stale)
    return len(chunks)


if __name__ == "__main__":
    for path in sys.argv[1:] or [str(config.BASE_DIR / "sample.pdf")]:
        print(f"{Path(path).name}: {ingest_file(path)} chunks stored")
