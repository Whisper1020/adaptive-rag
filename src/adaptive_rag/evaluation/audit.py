"""Independent, offline check of cross-split paraphrase and missing-data risks."""

import numpy as np

from adaptive_rag.providers.embeddings import BGE
from adaptive_rag.retrieval.vector import _unit_rows

from . import NEW, REG, SPLITS, E, read, rows, save
from .dataset import scan


def main():
    docs, _, _, _, _ = scan(NEW, read(E / "source/links.json"))
    encoder = BGE(offline=True)
    queries = []
    for s in SPLITS:
        for i, line in enumerate(
            (E / "source" / f"{s}.txt").read_text("utf8").splitlines(), 1
        ):
            q, _, gap = line.split(" ", 2)[2].partition("~")
            queries.append((s, f"{s[0]}{i:03}", q, gap))
    queries.extend(("regression", r["id"], r["query"], "") for r in rows(REG))

    def encode(texts):
        return _unit_rows(encoder.encode(texts), len(texts))

    m = encode([r[2] for r in queries])
    scores = m @ m.T
    pairs = []
    for i, (s, k, q, _) in enumerate(queries):
        if s != "test":
            continue
        for j, (t, k2, q2, _) in enumerate(queries):
            if t != s:
                pairs.append([round(float(scores[i, j]), 5), k, k2, q, q2])
    pairs.sort(reverse=True)
    print(len(pairs), pairs[:6])
    chunks = list(docs.chunks.values())
    passages = encode([c.retrieval_text for c in chunks])
    gaps = []
    for i, (s, k, q, gap) in enumerate(queries):
        if not gap:
            continue
        top = np.argsort(-(passages @ m[i]))[:6]
        gaps.append(
            dict(
                id=k,
                gap=gap,
                query=q,
                nearest=[chunks[x].chunk_id for x in top],
                review="review_pending",
            )
        )
    print([(r["id"], r["nearest"][0]) for r in gaps])
    save(
        E / "reviews/similarity.json",
        dict(
            encoder="BAAI/bge-small-zh-v1.5",
            pairs=len(pairs),
            nearest=pairs[:25],
            above_090=sum(p[0] >= 0.9 for p in pairs),
            boundaries=gaps,
        ),
    )


if __name__ == "__main__":
    main()
