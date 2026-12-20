import json
import sys

from adaptive_rag import cli


def test_cli_database_lifecycle(tmp_path, monkeypatch, capsys):
    def run(*args, rc=0):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "adaptive-rag",
                "--business-db-path",
                str(tmp_path / "demo.db"),
                "--offline",
                "--json",
                *args,
            ],
        )
        assert cli.main() == rc
        return json.loads(capsys.readouterr().out)

    assert run("--init-db")["initialized"]
    q = run("--adaptive", "帮我取消 ORD10003")
    aid = q["trace"]["business"]["pending_action"]["action_id"]
    assert (
        run("--session-id", "wrong", "--confirm-action-id", aid, rc=1)["error_code"]
        == "action_unavailable"
    )
    assert run("--confirm-action-id", aid)["written"]
    assert run("--confirm-action-id", aid)["replayed"]
    run("--init-db")
    assert "已取消" in run("--adaptive", "查 ORD10003")["answer"]["answer"]
    p = run("--adaptive", "申请退货 ORD10002")["trace"]["business"]["pending_action"]
    assert run("--reject-action-id", p["action_id"])["status"] == "rejected"
    assert not run("--confirm-action-id", p["action_id"], rc=1)["written"]


def test_retrieve_only_cannot_propose(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "adaptive-rag",
            "--adaptive",
            "--business-db-path",
            str(tmp_path / "demo.db"),
            "--offline",
            "--retrieve-only",
            "--json",
            "帮我取消 ORD10003",
        ],
    )
    assert cli.main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["answer"] is None
    assert not result["trace"]["business"]["pending_action"]
