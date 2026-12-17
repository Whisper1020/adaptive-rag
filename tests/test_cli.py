import json
import sys

import numpy as np
import pytest

from adaptive_rag import cli


class LocalEncoder:
    def __init__(self, *, offline):
        assert offline
        self.calls = []

    def encode(self, texts):
        self.calls.append(texts)
        return np.ones((len(texts), 3))


@pytest.fixture()
def sample(tmp_path, monkeypatch):
    (tmp_path / "sample.md").write_text(
        "# 说明\n## 配送\n运费8元\n## 时效\n三天", encoding="utf-8"
    )
    monkeypatch.setattr(cli, "BGE", LocalEncoder)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("AUTO_DOWNLOAD_NLTK", "False")
    return ["adaptive-rag", "--knowledge", str(tmp_path)]


def test_cli_json_offline(sample, monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        sample + ["--offline", "--json", "--context", "parent", "--top-k", "1", "运费"],
    )
    assert cli.main() == 0
    data = json.loads(capsys.readouterr().out)
    assert len(data["hits"]) == 1 and len(data["evidence"]) == 2
    assert data["answer"] is None


def test_cli_missing_key(sample, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", sample + ["运费"])
    assert cli.main() == 1
    assert "OPENAI_API_KEY" in capsys.readouterr().err


def test_cli_interactive(sample, monkeypatch, capsys):
    queries = iter(["", "运费", "时效", "/quit"])
    monkeypatch.setattr(sys, "argv", sample + ["--offline"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(queries))
    assert cli.main() == 0
    assert capsys.readouterr().out.count("实际证据") == 2
