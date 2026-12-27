"""CLI entry point. Offline evidence retrieval is the default."""

import argparse
import sys

from docqa.answer import ABSTAIN_TEXT, answer_with_groq
from docqa.retrieval import RetrievalIndex, make_chunks, read_document


def print_result(index: RetrievalIndex, question: str, args: argparse.Namespace) -> None:
    hits = index.search(question, top_k=args.top_k, min_score=args.min_score)
    if not hits:
        print(ABSTAIN_TEXT)
        return
    if args.mode == "groq":
        print("\nAnswer:", answer_with_groq(question, hits))
    else:
        print("\nRetrieved evidence (not a generated answer):")
    for hit in hits:
        print(f"\n[{hit.citation}] cosine={hit.score:.3f}\n{hit.text}")
    print("-" * 48)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("document", nargs="?", help="Path to a UTF-8 .txt or text PDF")
    parser.add_argument("--question", "-q", help="Single non-interactive query")
    parser.add_argument("--mode", choices=["offline", "groq"], default="offline")
    parser.add_argument("--retriever", choices=["tfidf", "lsa"], default="tfidf")
    parser.add_argument("--chunk-size", type=int, default=200)
    parser.add_argument("--overlap", type=int, default=30)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--min-score", type=float, default=None)
    args = parser.parse_args(argv)
    try:
        path = args.document or input("Enter path to your PDF or .txt file: ").strip()
        chunks = make_chunks(read_document(path), args.chunk_size, args.overlap)
        index = RetrievalIndex(chunks, args.retriever)
        print(f"DocQA | {index.method.upper()} index | {len(chunks)} chunks | {args.mode} mode")
        if args.question is not None:
            print_result(index, args.question, args)
            return 0
        print("Ask about your document. Type quit to exit.")
        while True:
            question = input("\nYour question: ").strip()
            if question.lower() in {"quit", "exit", "q"}:
                return 0
            if not question:
                continue
            try:
                print_result(index, question, args)
            except (ValueError, RuntimeError) as exc:
                print(f"Error: {exc}", file=sys.stderr)
    except (ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except (EOFError, KeyboardInterrupt):
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
