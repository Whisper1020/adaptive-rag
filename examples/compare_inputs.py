"""Score three embedding inputs using the same top five child passages (no LLM)."""

import argparse
import json
from pathlib import Path

from adaptive_rag.providers.embeddings import BGE
from adaptive_rag.retrieval import load_corpus
from adaptive_rag.retrieval.vector import VectorIndex


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "dataset", type=Path, help="JSONL with id, query, relevant_doc_ids"
    )
    args = parser.parse_args()
    questions = [
        json.loads(line)
        for line in args.dataset.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    corpus = load_corpus(Path(__file__).resolve().parents[1] / "knowledge")
    embedder = BGE(offline=True)
    for mode in ("body", "section", "full"):
        index = VectorIndex(corpus, embedder, mode)
        first, any_hit, all_hits = 0, 0, 0
        missed = []
        for q in questions:
            expected = set(q["relevant_doc_ids"])
            hits = index.search(q["query"])
            docs = [Path(hit.chunk.source).stem for hit in hits]
            first += docs[0] in expected
            any_hit += bool(expected.intersection(docs))
            all_hits += expected.issubset(docs)
            if not expected.intersection(docs):
                missed.append(q["id"])
        print(
            json.dumps(
                dict(
                    input=mode,
                    n=len(questions),
                    top1=first,
                    any_top5=any_hit,
                    all_top5=all_hits,
                    missed=missed,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
