"""Split PDFs and GitHub files into passages and index them in SQLite."""
from __future__ import annotations

import re
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
from pypdf import PdfReader

from github_source import github_chunks

CHUNK_CHARS = 800    # target maximum size of one passage
OVERLAP_CHARS = 150  # sentences repeated between neighbouring passages

SCHEMA = """
CREATE TABLE meta   (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE chunks (
    id        INTEGER PRIMARY KEY,
    path      TEXT    NOT NULL,  -- PDF file, or owner/repo/file
    page      INTEGER NOT NULL,  -- PDF page (0 for GitHub)
    text      TEXT    NOT NULL,
    url       TEXT    NOT NULL,  -- web link (empty for PDFs)
    location  TEXT    NOT NULL,  -- "page 2" or "lines 10-40"
    embedding BLOB    NOT NULL
);
CREATE VIRTUAL TABLE chunks_fts USING fts5(text, tokenize = 'porter unicode61');
"""


def split_text(text: str, size: int = CHUNK_CHARS, overlap: int = OVERLAP_CHARS) -> list[str]:
    """Pack whole sentences into chunks of at most `size` characters."""
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    pieces: list[str] = []
    for sentence in re.split(r"(?<=[.!?。！？])\s+", text):
        # Hard-wrap very long "sentences" (tables, lists without punctuation).
        while len(sentence) > size:
            cut = sentence.rfind(" ", 0, size)
            cut = cut if cut > 0 else size
            pieces.append(sentence[:cut])
            sentence = sentence[cut:].strip()
        if sentence:
            pieces.append(sentence)

    chunks: list[str] = []
    current: list[str] = []
    for piece in pieces:
        if current and len(" ".join(current + [piece])) > size:
            chunks.append(" ".join(current))
            # Carry the last few sentences forward as overlap.
            tail: list[str] = []
            for previous in reversed(current):
                candidate = [previous] + tail
                if (len(" ".join(candidate)) > overlap
                        or len(" ".join(candidate + [piece])) > size):
                    break
                tail = candidate
            current = tail
        current.append(piece)
    if current:
        chunks.append(" ".join(current))
    return chunks


def find_pdfs(inputs: list[str]) -> list[Path]:
    """Expand files and folders into a sorted list of PDF paths."""
    found: set[Path] = set()
    for item in inputs:
        path = Path(item).expanduser().resolve()
        if path.is_dir():
            found.update(p for p in path.rglob("*") if p.suffix.lower() == ".pdf")
        elif path.is_file() and path.suffix.lower() == ".pdf":
            found.add(path)
        else:
            raise ValueError(f"Not a PDF file or folder: {item}")
    if not found:
        raise ValueError("No PDF files found.")
    return sorted(found)


def extract_chunks(pdf: Path) -> list[tuple]:
    """Return (path, page, text, url, location) for every passage in the PDF."""
    rows = []
    try:
        for number, page in enumerate(PdfReader(pdf).pages, start=1):
            for chunk in split_text(page.extract_text() or ""):
                rows.append((str(pdf), number, chunk, "", f"page {number}"))
    except Exception as error:  # damaged or password-protected files
        raise ValueError(f"Could not read {pdf.name}: {error}") from error
    return rows


def build_index(inputs: list[str], db_path: str, qwen,
                repos: tuple | list = ()) -> tuple[int, int]:
    """(Re)build the index from PDFs and/or GitHub repositories.

    Returns (number of files, number of passages).
    """
    pdfs = find_pdfs(inputs) if inputs else []
    rows = []
    for pdf in pdfs:
        chunks = extract_chunks(pdf)
        if not chunks:
            print(f"Warning: no text in {pdf.name} (a scanned PDF needs OCR first).")
        rows.extend(chunks)
    files = len(pdfs)
    for repo in repos:
        count, chunks = github_chunks(repo)
        files += count
        rows.extend(chunks)
    if not rows:
        raise ValueError("No searchable text found.")

    print(f"Embedding {len(rows)} passages...", file=sys.stderr)
    vectors = np.array(qwen.embed([r[2] for r in rows]), dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-12

    # Build into a temporary file so a failed run never damages the old index.
    target = Path(db_path)
    temp = target.with_name(target.name + ".tmp")
    temp.unlink(missing_ok=True)
    with closing(sqlite3.connect(temp)) as db:
        db.executescript(SCHEMA)
        db.execute("INSERT INTO meta VALUES ('embed_model', ?)",
                   (qwen.settings.embed_model,))
        for i, (row, vector) in enumerate(zip(rows, vectors), start=1):
            db.execute("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?)",
                       (i, *row, vector.tobytes()))
            db.execute("INSERT INTO chunks_fts (rowid, text) VALUES (?, ?)", (i, row[2]))
        db.commit()
    temp.replace(target)
    return files, len(rows)
