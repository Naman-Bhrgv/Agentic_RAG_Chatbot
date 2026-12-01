"""Command line interface.

    python main.py ingest data/            index a PDF or a folder of PDFs
    python main.py ingest data/ --github owner/repo      PDFs and a repository
    python main.py ask "your question"     one question
    python main.py chat                    keep asking questions
    python main.py search "some words"     show search results only (no chat model)
"""
from __future__ import annotations

import argparse
import sys

from agent import Agent
from ingest import build_index
from qwen import Qwen, Settings, load_env_file
from search import Index


def show(answer, verbose: bool) -> None:
    if verbose:
        for query in answer.queries:
            print(f"  (searched: {query})")
        if answer.reason:
            print(f"  (reason: {answer.reason})")
    print(answer.render())


def run(args, qwen: Qwen) -> None:
    if args.command == "ingest":
        if not args.paths and not args.github:
            raise ValueError("Give a PDF path, --github owner/repo, or both.")
        files, passages = build_index(args.paths, args.db, qwen, args.github)
        print(f"Indexed {passages} passages from {files} file(s) into {args.db}")
        return

    index = Index(args.db, qwen)
    if args.command == "search":
        for rank, p in enumerate(index.search(args.query, args.top_k), start=1):
            print(f"{rank}. {p.label}\n   {p.text[:200]}...\n")
        return

    agent = Agent(qwen, index, args.top_k)
    if args.command == "ask":
        show(agent.ask(args.question), args.verbose)
        return

    print("Ask a question (empty line or Ctrl+C to quit).")
    print("Each question is answered on its own; there is no chat memory.")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not question:
            return
        show(agent.ask(question), args.verbose)


def main() -> int:
    parser = argparse.ArgumentParser(description="Question answering over PDFs and GitHub repositories with Qwen")
    parser.add_argument("--db", default="index.db", help="index file (default: index.db)")
    parser.add_argument("--top-k", type=int, default=5, help="passages per search")
    parser.add_argument("-v", "--verbose", action="store_true", help="show searches")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest")
    ingest.add_argument("paths", nargs="*", help="PDF files or folders")
    ingest.add_argument("--github", action="append", default=[], metavar="OWNER/REPO",
                        help="GitHub repository to index (can be repeated)")
    commands.add_parser("ask").add_argument("question")
    commands.add_parser("chat")
    commands.add_parser("search").add_argument("query")
    args = parser.parse_args()

    try:
        load_env_file()
        run(args, Qwen(Settings.from_env()))
        return 0
    except ValueError as error:
        print(f"Error: {error}", file=sys.stderr)
    except ImportError as error:
        print(f"Error: {error}\nRun: pip install -r requirements.txt", file=sys.stderr)
    except RuntimeError as error:  # includes running out of GPU memory
        print(f"Error while running the model: {error}\n"
              "If memory ran out, set QWEN_CHAT_MODEL to a smaller model.",
              file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
