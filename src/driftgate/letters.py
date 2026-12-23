"""Text that was written in one encoding and read in another."""

from __future__ import annotations


def _byte(letter: str) -> bytes:
    """Windows-1252 has five holes, and programs put the byte itself there."""
    try:
        return letter.encode("cp1252")
    except UnicodeEncodeError:
        return letter.encode("latin-1")


def repair_letters(text: str) -> str:
    """`MÃ¼nchen` was written as UTF-8 and read as something else."""
    try:
        return b"".join(_byte(letter) for letter in text).decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text
