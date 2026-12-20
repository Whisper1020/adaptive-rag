"""Use one frozen corpus and one local BGE for both exact cosine indexes."""

import argparse
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from qdrant_client import QdrantClient

from adaptive_rag.infra.vector import NumpyVectorStore, QdrantVectorStore, fingerprint
from adaptive_rag.providers.embeddings import BGE
from adaptive_rag.retrieval.ingest import load_corpus


def compare(dataset, endpoint):
    corpus = load_corpus(Path("knowledge"))
    encoder = BGE(offline=True)
    local = NumpyVectorStore(corpus, encoder)
    version = fingerprint(corpus)
    remote = QdrantVectorStore(
        QdrantClient(url=endpoint, check_compatibility=False, timeout=5),
        local,
        version + encoder.model_name,
        "evaluation",
    )
    rows = []
    try:
        for store in [local, remote]:
            store.search("预热", 5)
        for i, line in enumerate(dataset.read_text("utf8").splitlines()):
            if not line.strip():
                continue
            sample = json.loads(line)
            relevant = set(sample["relevant_doc_ids"])
            row = {"id": sample["id"]}
            for store in [local, remote] if i % 2 else [remote, local]:
                start = perf_counter()
                hits = store.search(sample["query"], 5)
                elapsed = (perf_counter() - start) * 1000
                found = relevant & {Path(h.chunk.source).stem for h in hits}
                row[store.backend] = dict(
                    rank=[h.chunk.chunk_id for h in hits],
                    hit=bool(found),
                    recall=len(found) / len(relevant),
                    ms=round(elapsed, 3),
                )
            rows.append(row)
        summary = {}
        for key in ["numpy", "qdrant"]:
            ms = sorted(row[key]["ms"] for row in rows)
            summary[key] = dict(
                hit=mean(row[key]["hit"] for row in rows),
                recall=mean(row[key]["recall"] for row in rows),
                median_ms=median(ms),
                mean_ms=mean(ms),
                p95_ms=ms[int(0.95 * len(ms))],
            )
        summary["identical_rank"] = sum(
            row["numpy"]["rank"] == row["qdrant"]["rank"] for row in rows
        )
        print(summary)
        return dict(
            model=encoder.model_name,
            dimension=remote.dim,
            mode="section",
            top_k=5,
            metric="cosine",
            fingerprint=version,
            documents=len(corpus.documents),
            points=len(corpus.chunks),
            queries=len(rows),
            summary=summary,
            rows=rows,
        )
    finally:
        remote.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", type=Path)
    p.add_argument("--endpoint", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(
        json.dumps(compare(args.dataset, args.endpoint), indent=2, ensure_ascii=False)
        + "\n",
        encoding="utf8",
    )
