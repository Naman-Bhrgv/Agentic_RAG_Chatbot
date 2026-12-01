"""Read the text files of a GitHub repository so they can be searched.

The whole repository is downloaded as one zip file (two API requests in total)
and read in memory; nothing from it is written to disk or executed.

Private repositories need a token in the GITHUB_TOKEN environment variable.
"""
from __future__ import annotations

import io
import json
import os
import re
import sys
import zipfile
from http.client import HTTPException
from pathlib import PurePosixPath
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

API_URL = "https://api.github.com"
MAX_ARCHIVE_BYTES = 100 * 1024 * 1024
MAX_FILE_BYTES = 200 * 1024
MAX_FILES = 2000
CHUNK_CHARS = 1200  # target size of one passage
OVERLAP_LINES = 5   # lines repeated between neighbouring passages

TEXT_SUFFIXES = set(
    ".md .mdx .rst .txt .py .js .jsx .mjs .cjs .ts .tsx .vue .svelte .java .kt "
    ".scala .go .rs .rb .php .c .h .cc .cpp .hpp .cs .swift .m .sh .ps1 .sql "
    ".html .css .scss .yaml .yml .toml .json .ini .cfg .xml .proto .tf .r".split()
)
TEXT_NAMES = {"readme", "license", "dockerfile", "makefile", "codeowners"}
SKIP_DIRS = {".git", "node_modules", "vendor", "dist", "build", "target",
             "venv", ".venv", "__pycache__"}
SKIP_NAMES = {
    # generated files
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml",
    # files that often hold secrets
    "credentials.json", "secrets.json", "secrets.yml", "secrets.yaml",
    "secrets.toml",
}


def parse_repo(spec: str) -> tuple[str, str, str]:
    """Accept owner/repo, owner/repo@branch or a github.com URL."""
    text = re.sub(r"^(https?://)?(www\.)?github\.com/", "", spec.strip()).rstrip("/")
    ref = "HEAD"  # the default branch
    for separator in ("/tree/", "@"):
        if separator in text:
            text, ref = text.split(separator, 1)
            break
    match = re.fullmatch(r"([A-Za-z0-9-]+)/([A-Za-z0-9._-]+?)(?:\.git)?", text)
    if not match or match.group(2) in (".", "..") or not ref or ".." in ref:
        raise ValueError(f"Not a GitHub repository: '{spec}'. Use owner/repo.")
    return match.group(1), match.group(2), ref


def _explain(error: HTTPError) -> str:
    if error.code == 401:
        return "GitHub rejected the token. Check GITHUB_TOKEN (it may have expired)."
    if error.code in (403, 429) and error.headers.get("X-RateLimit-Remaining") == "0":
        return "GitHub rate limit reached. Wait an hour, or set GITHUB_TOKEN."
    if error.code == 404:
        return ("GitHub found no such repository or branch. For a private repository, "
                "set GITHUB_TOKEN to a token that can read its contents.")
    return f"GitHub returned error {error.code}: {error.reason}"


def _get(url: str, limit: int, accept: str = "application/vnd.github+json") -> bytes:
    request = Request(url, headers={"Accept": accept, "User-Agent": "doc-chat-agent"})
    token = os.getenv("GITHUB_TOKEN", "").strip()
    if token:
        # "Unredirected": the token is not passed on to the download address.
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    try:
        with urlopen(request, timeout=60) as response:
            data = response.read(limit + 1)
    except HTTPError as error:
        raise ValueError(_explain(error)) from error
    except (URLError, OSError, HTTPException) as error:
        raise ValueError(f"Could not reach GitHub: {error}") from error
    if len(data) > limit:
        raise ValueError(
            f"The repository download is over {limit // (1024 * 1024)} MB, too large.")
    return data


def wanted(path: str) -> bool:
    """Is this a text file worth searching?"""
    file = PurePosixPath(path)
    name = file.name.lower()
    if SKIP_DIRS.intersection(file.parts[:-1]) or name in SKIP_NAMES:
        return False
    if name.startswith(".env") or ".min." in name:
        return False
    return file.suffix.lower() in TEXT_SUFFIXES or name in TEXT_NAMES


def read_archive(data: bytes) -> list[tuple[str, str]]:
    """Return (path, text) for each searchable file in a GitHub zip download."""
    files = []
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for info in sorted(archive.infolist(), key=lambda i: i.filename):
                # Every entry sits inside one top folder such as owner-repo-abc123/
                path = info.filename.partition("/")[2]
                if info.is_dir() or not path or not wanted(path):
                    continue
                if info.file_size > MAX_FILE_BYTES:
                    continue
                raw = archive.read(info)
                if b"\0" in raw:  # binary
                    continue
                try:
                    text = raw.decode("utf-8-sig")
                except UnicodeDecodeError:
                    continue
                if text.strip():
                    files.append((path, text))
    except zipfile.BadZipFile as error:
        raise ValueError("GitHub did not return a valid zip file.") from error
    if len(files) > MAX_FILES:
        print(f"Warning: only the first {MAX_FILES} of {len(files)} files are indexed.",
              file=sys.stderr)
    return files[:MAX_FILES]


def chunk_lines(text: str) -> list[tuple[int, int, str]]:
    """Split into (first line, last line, text), keeping whole lines."""
    lines = [line.rstrip("\r") for line in text.split("\n")]
    if lines and not lines[-1]:
        lines.pop()
    chunks = []
    start = 0
    while start < len(lines):
        end, size = start, 0
        while end < len(lines) and (
                end == start or size + len(lines[end]) + 1 <= CHUNK_CHARS):
            size += len(lines[end]) + 1
            end += 1
        body = "\n".join(lines[start:end])
        if body.strip():
            chunks.append((start + 1, end, body[: 2 * CHUNK_CHARS]))
        if end == len(lines):
            break
        # Step back a few lines for context, if the next line still fits.
        start_next = end - min(OVERLAP_LINES, (end - start) // 4)
        while start_next < end and sum(
                len(line) + 1 for line in lines[start_next : end + 1]) > CHUNK_CHARS:
            start_next += 1
        start = start_next
    return chunks


def github_chunks(spec: str) -> tuple[int, list[tuple]]:
    """Download a repository. Returns (number of files, passage rows).

    Each row is (path, page, text, url, location), as stored in the index.
    """
    owner, repo, ref = parse_repo(spec)
    base = f"{API_URL}/repos/{owner}/{repo}"
    token_note = "using GITHUB_TOKEN" if os.getenv("GITHUB_TOKEN") else "no token"
    print(f"Connecting to {owner}/{repo} ({token_note})...", file=sys.stderr)
    # Pin the exact commit, so line links stay correct after later changes.
    sha = _get(f"{base}/commits/{quote(ref)}", 1000,
               accept="application/vnd.github.sha").decode("ascii", "replace").strip()
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError(f"Unexpected reply from GitHub for {owner}/{repo}.")

    print(f"Downloading {owner}/{repo} at commit {sha[:7]}...", file=sys.stderr)
    files = read_archive(_get(f"{base}/zipball/{sha}", MAX_ARCHIVE_BYTES))

    rows = []
    for path, text in files:
        full_path = f"{owner}/{repo}/{path}"
        # Without ?plain=1 GitHub renders Markdown and ignores line numbers.
        plain = "?plain=1" if path.lower().endswith((".md", ".mdx", ".rst")) else ""
        file_url = f"https://github.com/{owner}/{repo}/blob/{sha}/{quote(path)}{plain}"
        for first, last, body in chunk_lines(text):
            rows.append((full_path, 0, f"File: {full_path}\n{body}",
                         f"{file_url}#L{first}-L{last}", f"lines {first}-{last}"))
    return len(files), rows
