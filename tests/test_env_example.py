"""The example file has to list every setting, and nothing that does not exist."""

from __future__ import annotations

from pathlib import Path

from driftgate.settings import Settings


def test_env_example_matches_the_settings() -> None:
    text = (Path(__file__).parent.parent / ".env.example").read_text(encoding="utf-8")
    keys = {
        line.lstrip("# ").split("=", 1)[0]
        for line in text.splitlines()
        if "=" in line and line.lstrip("# ").split("=", 1)[0].isupper()
    }
    prefix = str(Settings.model_config.get("env_prefix", ""))
    assert keys == {f"{prefix}{field}".upper() for field in Settings.model_fields}
