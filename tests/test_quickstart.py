"""The quickstart example runs end to end."""

import runpy
from pathlib import Path


def test_quickstart_runs(capsys):
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "quickstart.py"))
    out = capsys.readouterr().out
    assert "IPCW-DR" in out and "learned policy" in out
