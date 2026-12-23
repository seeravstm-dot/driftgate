"""A second data set, for accidents that cannot happen to the shop of the demo."""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl

import driftgate
from driftgate.check import Result, check
from driftgate.learn import Learned, from_frame
from driftgate.reference import BATCH

DAYS = 20
_START = dt.datetime(2026, 3, 2)


def machines(day: int) -> pl.DataFrame:
    dice = np.random.default_rng(1000 + day)
    rows = int(dice.integers(500, 900))
    number = dice.integers(0, 10**6, rows)
    kinds = dice.choice(["Drill", "Lathe", "Press", "Robot"], rows, p=[0.4, 0.3, 0.2, 0.1])
    hours = np.sort(np.clip(dice.normal(13, 2.5, rows), 0, 23.9))
    start = _START + dt.timedelta(days=day)
    return pl.DataFrame(
        {
            "serial": [f"SN{one:06d}" for one in number],
            "kind": kinds,
            "operator": [f"{a}. {b}" for a, b in _people(dice, rows)],
            "temperature": np.round(dice.normal(24, 5, rows), 1),
            "balance": np.round(dice.normal(40, 25, rows), 2),
            "parts": dice.poisson(1200, rows),
            "seen": [start + dt.timedelta(seconds=round(hour * 3600)) for hour in hours],
            "due": [start.date() + dt.timedelta(days=int(n)) for n in dice.integers(20, 90, rows)],
        }
    )


def _people(dice: np.random.Generator, rows: int) -> list[tuple[str, str]]:
    names = ["Novak", "Garcia", "Muller", "Rossi", "Dubois", "Kowalski", "Jensen", "Silva"]
    more = [f"{one}{two.lower()}" for one in names for two in names if one != two]
    letters = "ABCDEFGHJKLM"
    return [
        (letters[i], more[j])
        for i, j in zip(
            dice.integers(0, len(letters), rows), dice.integers(0, len(more), rows), strict=True
        )
    ]


def learned_machines(days: int = DAYS) -> Learned:
    parts = [machines(i).with_columns(pl.lit(f"day {i}").alias(BATCH)) for i in range(days)]
    return from_frame(pl.concat(parts), "machines", 100_000)


def look(known: Learned, frame: pl.DataFrame, name: str = "today") -> Result:
    return check(name, frame, known.contract, known.reference)


def redo(frame: pl.DataFrame, result: Result) -> pl.DataFrame:
    """Runs the printed code, as a reader of the report would do it."""
    rows = frame
    for step in result.steps:
        rows = eval(step, {"pl": pl, "driftgate": driftgate, "rows": rows})
    return rows


def same(one: pl.DataFrame, two: pl.DataFrame) -> bool:
    floats = [name for name, dtype in two.schema.items() if dtype.is_float()]
    if one.schema != two.schema:
        return False
    return one.with_columns(pl.col(floats).round(6)).equals(
        two.with_columns(pl.col(floats).round(6))
    )
