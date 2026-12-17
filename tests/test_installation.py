"""Exercise the installed package without relying on the checkout as cwd."""

import subprocess
import sys
import tomllib
from pathlib import Path


def test_installed_version(tmp_path):
    root = Path(__file__).resolve().parents[1]
    metadata = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import adaptive_rag; print(adaptive_rag.__version__)",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == metadata["project"]["version"]
