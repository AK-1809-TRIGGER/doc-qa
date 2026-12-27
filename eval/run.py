"""Measure retrieval, not answer truthfulness, on a fixed synthetic corpus."""

import argparse
import json
from pathlib import Path
from statistics import mean

from docqa.retrieval import RetrievalIndex, make_chunks


def evaluate(path: Path, method: str, top_k: int, min_score: float | None = None) -> dict:
    fixture = json.loads(path.read_text(encoding="utf-8"))
    index = RetrievalIndex(make_chunks(fixture["pages"]), method)
    rows = []
    recalls, reciprocal_ranks, unanswerable = [], [], []
    for case in fixture["cases"]:
        relevant = set(case["relevant"])
        retrieved = [hit.citation for hit in index.search(case["question"], top_k, min_score)]
        row = {"question": case["question"], "relevant": sorted(relevant), "retrieved": retrieved}
        if relevant:
            recall = len(relevant.intersection(retrieved)) / len(relevant)
            first = next((i for i, cid in enumerate(retrieved, 1) if cid in relevant), None)
            rr = 1 / first if first else 0
            recalls.append(recall)
            reciprocal_ranks.append(rr)
            row.update(recall=recall, reciprocal_rank=rr)
        else:
            abstained = not retrieved
            unanswerable.append(abstained)
            row["abstained"] = abstained
        rows.append(row)
    return {
        "fixture": fixture["description"],
        "retriever": method,
        "k": top_k,
        "case_count": len(rows),
        "answerable_count": len(recalls),
        "unanswerable_count": len(unanswerable),
        "recall_at_k": mean(recalls) if recalls else None,
        "mrr_at_k": mean(reciprocal_ranks) if reciprocal_ranks else None,
        "unanswerable_abstention_rate": mean(unanswerable) if unanswerable else None,
        "cases": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=Path(__file__).with_name("fixture.json"))
    parser.add_argument("--retriever", choices=["tfidf", "lsa"], default="tfidf")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--min-score", type=float)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = evaluate(args.fixture, args.retriever, args.top_k, args.min_score)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"{result['retriever'].upper()} on {result['case_count']} synthetic questions (k={result['k']})")
        print(f"Recall@{result['k']}: {result['recall_at_k']:.3f} | MRR@{result['k']}: {result['mrr_at_k']:.3f}")
        print(f"Unanswerable abstention: {result['unanswerable_abstention_rate']:.3f}")
        for case in result["cases"]:
            print(f"- {case['question']} -> {case['retrieved']} (expected {case['relevant']})")


if __name__ == "__main__":
    main()
