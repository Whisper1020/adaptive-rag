"""Offline artifacts. Runtime graph never imports this package."""

import hashlib
import json
from pathlib import Path

ROOT = Path.cwd()
E = ROOT / "eval"
OLD = ROOT / "knowledge"
NEW = ROOT / "knowledge_expanded"
REG = E / "datasets/regression/rag_eval.jsonl"
SPLITS = ("development", "test")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(p):
    return digest(p.read_bytes())


def render(obj):
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def read(p):
    return json.loads(p.read_text("utf-8-sig"))


def rows(p):
    return [json.loads(x) for x in p.read_text("utf-8-sig").splitlines() if x.strip()]


def save(p, obj):
    p.parent.mkdir(exist_ok=True, parents=True)
    p.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        "utf8",
        newline="\n",
    )


def unique(items, key):
    result = {}
    for x in items:
        k = x[key]
        if k in result:
            raise ValueError(f"duplicate {key}: {k}")
        result[k] = x
    return result
