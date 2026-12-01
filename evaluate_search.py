"""Search and context evaluation.

Search: which documents are retrieved, and where they rank.
Context: which passages are selected, and how large they are.

    python evaluate_search.py                  summary and the queries to look at
    python evaluate_search.py -v               also list every query
    python evaluate_search.py --json out.json  also save the numbers to compare later

The latest run is saved in eval/results/ for the dashboard (python web.py --dashboard).

Metrics (per query, then averaged over all queries):
  Recall@k  share of the relevant documents that appear in the top k documents
  AP        precision at the rank of each relevant document, summed and divided
            by the number of relevant documents (a missed one counts as 0)
  MAP       the mean of AP
  Context Recall@k  share of the required evidence found in the top k passages
  Context Tokens@k  Qwen tokens in those k passages, including their source labels

It builds its own temporary index from the documents listed in the query file, so
your index.db is not touched. It loads the embedding model and the Qwen tokenizer,
not the chat model.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from agent import format_passage
from ingest import build_index
from qwen import Qwen, Settings, load_env_file
from search import Index

ROOT = Path(__file__).parent
QUERIES = ROOT / "eval" / "search_queries.json"
RESULTS = ROOT / "eval" / "results"  # latest runs, shown by the dashboard


def timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(path: Path, data: dict) -> None:
    """Write through a temporary file, so the dashboard never reads half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def group_by_type(results: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for r in results:
        groups.setdefault(r.get("type", "other"), []).append(r)
    return groups


def rank_documents(passages: list) -> list[str]:
    """Turn ranked passages into ranked documents (a document's best passage counts)."""
    return list(dict.fromkeys(p.name for p in passages))


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def average_precision(ranked: list[str], relevant: set[str]) -> float:
    hits, total = 0, 0.0
    for rank, document in enumerate(ranked, start=1):
        if document in relevant:
            hits += 1
            total += hits / rank
    return total / len(relevant)


def contains(passage, item: dict) -> bool:
    """Does this passage hold this piece of evidence? Ignores case and line breaks."""
    def normalize(text: str) -> str:
        return " ".join(text.split()).casefold()

    return (passage.name == item["document"]
            and normalize(item["text"]) in normalize(passage.text))


def context_recall(selected: list, evidence: list[dict]) -> float:
    found = sum(any(contains(p, item) for p in selected) for item in evidence)
    return found / len(evidence)


def context_tokens(selected: list, count_tokens) -> int:
    context = "\n\n".join(format_passage(n, p) for n, p in enumerate(selected, start=1))
    return count_tokens(context)


def check_evidence(passages: list, queries: list[dict]) -> None:
    """A mistyped phrase would silently lower recall, so every one must exist."""
    missing = [f"{q['id']}: '{item['text']}' in {item['document']}"
               for q in queries for item in q["evidence"]
               if not any(contains(p, item) for p in passages)]
    if missing:
        raise ValueError("Evidence not found in any passage:\n  " + "\n  ".join(missing))


def load_queries(path: Path) -> tuple[list[str], list[dict]]:
    """Read and check the query file, so a labelling typo can't skew the scores."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        documents, queries = data["documents"], data["queries"]
        seen = set()
        for query in queries:
            if query["id"] in seen:
                raise ValueError(f"duplicate id {query['id']}")
            seen.add(query["id"])
            relevant = query["relevant"]
            if not query["query"].strip() or not relevant:
                raise ValueError(f"{query['id']} needs a query and a relevant document")
            if len(set(relevant)) != len(relevant) or not set(relevant) <= set(documents):
                raise ValueError(f"{query['id']} has an unknown or repeated document")
            evidence = query["evidence"]
            if any(not item["text"].strip() for item in evidence):
                raise ValueError(f"{query['id']} has empty evidence text")
            if {item["document"] for item in evidence} != set(relevant):
                raise ValueError(f"{query['id']} needs evidence from each relevant "
                                 "document, and no others")
        if not queries:
            raise ValueError("there are no queries")
        if len({Path(d).name for d in documents}) != len(documents):
            raise ValueError("two documents have the same file name")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"Problem in query file {path}: {error}") from error
    return documents, queries


def evaluate(index, queries: list[dict], ks: list[int], context_ks: list[int],
             count_tokens) -> list[dict]:
    results = []
    for query in queries:
        # Ask for every passage the search returns, to get the full document ranking.
        # Its first k passages are what the app would select with top_k=k.
        found = index.search(query["query"], len(index.passages))
        ranked = rank_documents(found)
        relevant = set(query["relevant"])
        results.append({
            **query,
            "ranking": ranked,
            "recall": {k: recall_at_k(ranked, relevant, k) for k in ks},
            "ap": average_precision(ranked, relevant),
            "context_recall": {k: context_recall(found[:k], query["evidence"])
                               for k in context_ks},
            "context_tokens": {k: context_tokens(found[:k], count_tokens)
                               for k in context_ks},
        })
    return results


def summarize(results: list[dict], ks: list[int]) -> dict:
    count = len(results)
    return {
        "queries": count,
        **{f"recall@{k}": sum(r["recall"][k] for r in results) / count for k in ks},
        # Recall@k can't reach 1 when a query has more than k relevant documents.
        **{f"best_possible_recall@{k}":
           sum(min(k, len(r["relevant"])) / len(r["relevant"]) for r in results) / count
           for k in ks},
        "map": sum(r["ap"] for r in results) / count,
    }


def summarize_context(results: list[dict], context_ks: list[int]) -> dict:
    return {f"{name}@{k}": sum(r[name][k] for r in results) / len(results)
            for name in ("context_recall", "context_tokens") for k in context_ks}


def report(results: list[dict], ks: list[int], context_ks: list[int],
           verbose: bool) -> None:
    columns = "".join(f"{f'R@{k}':>7}" for k in ks)
    if verbose:
        print(f"\n{'ID':<5}{columns}{'AP':>7}  Query")
        for r in results:
            values = "".join(f"{r['recall'][k]:>7.2f}" for k in ks)
            print(f"{r['id']:<5}{values}{r['ap']:>7.2f}  {r['query']}")

    overall = summarize(results, ks)
    print("\nOverall")
    for k in ks:
        print(f"  Recall@{k}  {overall[f'recall@{k}']:.3f}   "
              f"(best possible {overall[f'best_possible_recall@{k}']:.3f})")
    print(f"  MAP       {overall['map']:.3f}")

    context = summarize_context(results, context_ks)
    print("\nContext (top k passages, average per query)")
    for k in context_ks:
        print(f"  Context Recall@{k}  {context[f'context_recall@{k}']:.3f}   "
              f"Context Tokens@{k}  {context[f'context_tokens@{k}']:.0f}")

    print(f"\n{'By query type':<18}{'n':>4}{columns}{'MAP':>7}")
    for kind, group in group_by_type(results).items():
        s = summarize(group, ks)
        values = "".join(f"{s[f'recall@{k}']:>7.2f}" for k in ks)
        print(f"{kind:<18}{len(group):>4}{values}{s['map']:>7.2f}")

    weak = [r for r in results if r["ap"] < 1]
    print(f"\nQueries to look at (a wrong document ranked too high): {len(weak)}")
    for r in weak:
        print(f"  {r['id']} (AP {r['ap']:.2f}) {r['query']}")
        print(f"      expected: {', '.join(r['relevant'])}")
        print("      ranking:  " + " > ".join(r["ranking"]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate search and context")
    parser.add_argument("--queries", type=Path, default=QUERIES)
    parser.add_argument("--docs", type=Path, default=ROOT / "data",
                        help="folder holding the documents (default: data/)")
    parser.add_argument("--k", type=int, nargs="+", default=[1, 3],
                        help="cut-offs for Recall@k (default: 1 3)")
    parser.add_argument("--context-k", type=int, nargs="+", default=[1, 3, 5],
                        help="passage cut-offs for the context metrics (default: 1 3 5)")
    parser.add_argument("--json", type=Path, help="save the results to this file")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    try:
        if min(args.k + args.context_k) < 1:
            raise ValueError("--k and --context-k values must be 1 or more")
        ks, context_ks = sorted(set(args.k)), sorted(set(args.context_k))
        load_env_file()
        qwen = Qwen(Settings.from_env())
        documents, queries = load_queries(args.queries)
        # Labels use file names, as shown in search results.
        for query in queries:
            query["relevant"] = [Path(d).name for d in query["relevant"]]
            for item in query["evidence"]:
                item["document"] = Path(item["document"]).name
        paths = [str(args.docs / d) for d in documents]
        with tempfile.TemporaryDirectory() as folder:
            db = str(Path(folder) / "eval.db")
            _, passages = build_index(paths, db, qwen)
            index = Index(db, qwen)
            check_evidence(list(index.passages.values()), queries)
            results = evaluate(index, queries, ks, context_ks, qwen.count_tokens)

        print(f"\nSearch and context evaluation: {len(queries)} queries, {len(documents)} documents, "
              f"{passages} passages\nEmbedding model: {qwen.settings.embed_model}\n"
              f"Tokenizer: {qwen.tokenizer_name}")
        report(results, ks, context_ks, args.verbose)
        def summary(group: list[dict]) -> dict:
            return {**summarize(group, ks), **summarize_context(group, context_ks)}

        data = {
            "created": timestamp(), "embed_model": qwen.settings.embed_model,
            "tokenizer": qwen.tokenizer_name, "documents": len(documents),
            "passages": passages, "ks": ks, "context_ks": context_ks,
            "summary": summary(results),
            "by_type": {kind: summary(g) for kind, g in group_by_type(results).items()},
            "results": results,
        }
        write_json(RESULTS / "search.json", data)
        print("\nDashboard updated. View it with: python web.py --dashboard")
        if args.json:
            write_json(args.json, data)
            print(f"Saved to {args.json}")
    except (ValueError, ImportError, RuntimeError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
