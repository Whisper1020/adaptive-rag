"""Preserve mixed product codes before segmenting Chinese spans."""

import re
import unicodedata

import jieba

_PARTS = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*|[\u3400-\u9fff]+")


def tokenize(text: str) -> list[str]:
    tokens = []
    for part in _PARTS.findall(unicodedata.normalize("NFKC", text).lower()):
        if part.isascii():
            tokens.append(part)
        else:
            tokens.extend(jieba.lcut(part))
    return tokens
