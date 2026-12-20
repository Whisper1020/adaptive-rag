"""Immutable, content-addressed collections. All methods run outside the event loop."""

import json
from dataclasses import asdict
from hashlib import sha256
from typing import Protocol
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import models

from ..retrieval.base import Hit, validate_query
from ..retrieval.vector import VectorIndex, _unit_rows


def fingerprint(corpus):
    content = [asdict(c) for c in corpus.chunks.values()]
    return sha256(
        json.dumps(content, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


# Identify bundled snapshots by content, including when mounted at a custom path.
SNAPSHOTS = {
    "0acb06084a9007aea4b667b055521f97f043a3eb07a395bc7fcb3cd7e008398a": "v1",
    "13569413d36016cd2ad1bc41147d55d30a9c9b0b90975dce4aa34f2a23aa5667": "v2-rc1",
}


def corpus_info(corpus):
    key = fingerprint(corpus)
    return dict(
        version=SNAPSHOTS.get(key, "custom"),
        fingerprint=key,
        documents=len(corpus.documents),
        chunks=len(corpus.chunks),
    )


class VectorStore(Protocol):
    def search(self, query: str, top_k: int) -> list[Hit]: ...
    def healthy(self) -> bool: ...
    def close(self) -> None: ...


class NumpyVectorStore(VectorIndex):
    backend = "numpy"

    def healthy(self):
        return len(self.chunks) == len(self.matrix)

    def close(self):
        pass


class QdrantVectorStore:
    backend = "qdrant"

    def __init__(self, client, index, version, prefix="policies"):
        self.client = client
        self.index = index
        self.by_id = {c.chunk_id: c for c in index.chunks}
        self.dim = index.matrix.shape[1]
        self.collection = (
            prefix
            + "_"
            + sha256(
                (version + str(self.dim)).encode() + index.matrix.tobytes()
            ).hexdigest()[:32]
        )
        if not client.collection_exists(self.collection):
            client.create_collection(
                self.collection,
                vectors_config=models.VectorParams(
                    size=self.dim, distance=models.Distance.COSINE
                ),
            )
        self.check_config()
        # Wait for the whole snapshot before publishing the retriever.
        for begin in range(0, len(index.chunks), 64):
            points = [
                models.PointStruct(
                    id=str(uuid5(NAMESPACE_URL, c.chunk_id)),
                    vector=index.matrix[i].tolist(),
                    payload=asdict(c)
                    | dict(chunk_id=c.chunk_id, parent_id=c.parent_id),
                )
                for i, c in enumerate(index.chunks[begin : begin + 64], begin)
            ]
            client.upsert(collection_name=self.collection, points=points, wait=True)
        if not self.healthy():
            raise RuntimeError("Qdrant 快照数量不匹配")

    def check_config(self):
        params = self.client.get_collection(self.collection).config.params.vectors
        if params.size != self.dim or params.distance != models.Distance.COSINE:
            raise ValueError("Qdrant 向量配置不兼容")

    def healthy(self):
        self.check_config()
        return self.client.count(
            collection_name=self.collection, exact=True
        ).count == len(self.by_id)

    def search(self, query, top_k=5):
        validate_query(query, top_k)
        v = _unit_rows(self.index.embedder.encode([query]), 1)[0]
        if v.size != self.dim:
            raise ValueError("查询维度不匹配")
        points = self.client.query_points(
            collection_name=self.collection,
            query=v.tolist(),
            limit=top_k,
            with_payload=["chunk_id"],
            search_params=models.SearchParams(exact=True),
        ).points
        if len(points) != min(top_k, len(self.by_id)):
            raise RuntimeError("不完整的检索快照")
        return [
            Hit(self.by_id[p.payload["chunk_id"]], p.score, i + 1)
            for i, p in enumerate(points)
        ]

    def close(self):
        self.client.close()
