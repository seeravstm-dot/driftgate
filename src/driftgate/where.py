"""Finds the part of a file where something has changed: one shop, or everything after row 4,212."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import polars as pl
from numpy.typing import NDArray

from driftgate.buckets import Aspect
from driftgate.noise import Counts, moved, shares
from driftgate.reference import EVERYWHERE, Reference, Where

# A part with fewer rows proves nothing, and nearly everything is not a part.
_FEWEST = 25
_LARGEST = 0.9
_MOST_VALUES = 3


def places(reference: Reference, aspect: Aspect, rows: pl.DataFrame) -> Iterator[Where]:
    """The parts that explain the change, the simplest first, and then the whole file."""
    labels = rows.select(aspect.bucket().alias("b")).to_series()
    found = []
    for column in reference.categories():
        if column != aspect.column and column in rows.columns:
            where = _by_value(reference, aspect, rows, labels, column)
            if where:
                left = reference.gap_of(aspect, _outside(rows, labels, where), where, inside=False)
                found.append((len(where.values), left.score, where))
    for _, _, where in sorted(found, key=lambda item: item[:2]):
        yield where
    start = _from_row(reference, aspect, labels)
    if start:
        yield start
    yield EVERYWHERE


def _gain(
    reference: Reference, column: str, rows: pl.DataFrame, back: pl.DataFrame
) -> NDArray[np.float64]:
    """How much more likely every row is after it was turned back."""
    likely = []
    for aspect in reference.aspects(column):
        buckets, habit = reference.habit(aspect)
        size = habit.total.sum() + len(buckets)
        weight = dict(zip(buckets, np.log((habit.total + 0.5) / size).tolist(), strict=True))
        never = float(np.log(0.05 / size))
        likely.append(
            aspect.bucket().replace_strict(weight, default=never, return_dtype=pl.Float64)
        )
    now, then = (
        table.select(pl.sum_horizontal(likely).alias("w")).to_series().to_numpy()
        for table in (rows, back)
    )
    # A tiny price, so that rows that are as good as before stay as they are.
    result: NDArray[np.float64] = then - now - 1e-6
    return result


def _start(gain: NDArray[np.float64]) -> tuple[int, float]:
    after = np.cumsum(gain[::-1])[::-1]
    start = int(np.argmax(after))
    return start, float(after[start])


def first_row(
    reference: Reference, column: str, rows: pl.DataFrame, back: pl.DataFrame, near: int
) -> int:
    """The exact row from which on a repair makes sense, if the rough one is known."""
    start, better = _start(_gain(reference, column, rows, back))
    return start if better > 0 and 0 < start < len(rows) - 1 else near


def of_idea(
    reference: Reference, column: str, rows: pl.DataFrame, back: pl.DataFrame
) -> Iterator[Where]:
    """The rows that look better when they are turned back, one by one.

    This also works for files that are sorted by time or by shop, where the first half never
    looks like the second one.
    """
    gain = _gain(reference, column, rows, back)
    if gain.max(initial=0.0) <= 0:
        return
    found: list[tuple[float, Where]] = []
    for name in reference.categories():
        if name == column or name not in rows.columns:
            continue
        table = pl.DataFrame({"v": rows[name].cast(pl.String), "g": gain}).drop_nulls("v")
        sums = table.group_by("v").agg(pl.col("g").sum(), pl.len().alias("n"))
        better = sums.filter((pl.col("g") > 5) & (pl.col("n") >= _FEWEST))
        if 0 < len(better) <= min(_MOST_VALUES, len(sums) / 2):
            where = Where(name, tuple(sorted(better["v"])))
            found.append((float(better["g"].sum()) - 3 * len(better), where))
    start, better_by = _start(gain)
    if _FEWEST <= start <= len(gain) - _FEWEST and better_by > 5:
        found.append((better_by - 5, Where(from_row=start)))
    for _, where in sorted(found, key=lambda item: -item[0])[:2]:
        yield where


def _outside(rows: pl.DataFrame, labels: pl.Series, where: Where) -> pl.Series:
    return labels.filter(~rows.select(where.mask.fill_null(False)).to_series())


def _by_value(
    reference: Reference, aspect: Aspect, rows: pl.DataFrame, labels: pl.Series, column: str
) -> Where | None:
    names, now, usual = _crossed(reference, aspect, rows, labels, column)
    if len(names) < 2:
        return None
    sizes = now.sum(axis=1)
    own = moved(now, usual)
    # The rows that a value moves, compared with all rows of the file.
    order = np.argsort(-own * sizes)
    chosen: list[int] = []
    for i in order[:_MOST_VALUES]:
        if sizes[i] < _FEWEST:
            break
        chosen.append(int(i))
        if sizes[chosen].sum() > _LARGEST * sizes.sum() or len(chosen) > len(names) / 2:
            return None
        where = Where(column, tuple(sorted(names[one] for one in chosen)))
        rest = reference.gap_of(aspect, _outside(rows, labels, where), where, inside=False)
        if rest.distance > rest.typical:
            continue
        mask = rows.select(where.mask.fill_null(False)).to_series()
        part = reference.gap_of(aspect, labels.filter(mask), where)
        return where if part.wide and part.distance > 3 * rest.distance else None
    return None


def _crossed(
    reference: Reference, aspect: Aspect, rows: pl.DataFrame, labels: pl.Series, column: str
) -> tuple[list[str], Counts, Counts]:
    """Rows by value and bucket, now and in the reference."""
    text = pl.col(column).cast(pl.String).alias("v")
    new = rows.select(text).with_columns(labels.alias("b")).drop_nulls("v")
    old = reference.frame.select(text).with_columns(reference.labelled(aspect).alias("b"))
    tables = [table.group_by("v", "b").len() for table in (new, old.drop_nulls("v"))]
    names = sorted(tables[0]["v"].unique())
    buckets = {name: i for i, name in enumerate(sorted({*tables[0]["b"], *tables[1]["b"]}))}
    places = {name: i for i, name in enumerate(names)}
    result = []
    for table in tables:
        counts = np.zeros((len(names), len(buckets)))
        for value, bucket, size in table.iter_rows():
            if value in places:
                counts[places[value], buckets[bucket]] = size
        result.append(counts)
    return names, result[0], result[1]


def _from_row(reference: Reference, aspect: Aspect, labels: pl.Series) -> Where | None:
    """The row from which on the values come from somewhere else."""
    if aspect.name == "span" or len(labels) < 4 * _FEWEST:
        return None
    gap = reference.gap_of(aspect, labels)
    place = {name: i for i, name in enumerate(gap.buckets)}
    codes: NDArray[np.int64] = np.array([place[name] for name in labels], dtype=np.int64)
    usual = shares(gap.usual)
    # The strange source, as the last rows show it. If they are not strange, there is no such row.
    tail = codes[-max(_FEWEST, len(codes) // 20) :]
    strange = shares(np.bincount(tail, minlength=len(usual)).astype(np.float64))
    for _ in range(3):
        one, two = strange * 0.98 + 0.02 / len(usual), usual * 0.98 + 0.02 / len(usual)
        gain = np.log(one / two)[codes]
        # The best place to change from one source to the other.
        start = int(np.argmax(np.cumsum(gain[::-1])[::-1]))
        rest = codes[start:]
        if len(rest) < _FEWEST or start < _FEWEST:
            return None
        strange = shares(np.bincount(rest, minlength=len(usual)).astype(np.float64))
    before, after = (
        reference.gap_of(aspect, labels[:start]),
        reference.gap_of(aspect, labels[start:]),
    )
    if before.distance <= before.typical and after.wide:
        return Where(from_row=start)
    return None
