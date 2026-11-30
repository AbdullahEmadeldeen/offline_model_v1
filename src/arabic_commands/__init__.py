"""Offline Arabic ON/OFF command research package."""

from pathlib import Path


def project_root(start: Path | None = None) -> Path:
    """Walk upward from a notebook, script, or current directory to pyproject.toml."""
    here = (start or Path.cwd()).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "configs" / "base.yaml").is_file():
            return candidate
    raise FileNotFoundError("Project root not found; start inside offline_model_v1")
