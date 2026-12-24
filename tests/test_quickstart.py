"""The quickstart example runs end to end."""

import runpy
from pathlib import Path


def test_quickstart_runs(capsys):
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / "quickstart.py"))
    out = capsys.readouterr().out
    assert "IPCW-DR" in out and "learned policy" in out


def test_readme_quickstart(capsys):
    """The README block should work in an empty namespace, including the target policy."""
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    section = readme.split("## Quickstart", 1)[1]
    code = section.split("```python", 1)[1].split("```", 1)[0]
    exec(compile(code, "README.md", "exec"), {})
    assert "Uniform policy RMST" in capsys.readouterr().out
