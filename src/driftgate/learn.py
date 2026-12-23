"""Writes the first version of a contract from files that were good."""

from __future__ import annotations

import hashlib
import itertools
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import polars as pl

from driftgate import relations
from driftgate.buckets import Kind, days_from_middle, shape_of
from driftgate.contract import Batches, ColumnRule, Contract, Every, Rows, type_name
from driftgate.errors import DriftgateError
from driftgate.files import read, typed
from driftgate.reference import BATCH, Reference, sample

# A rule that says "never" or "only these" needs at least this many rows behind it.
_ENOUGH = 200
_MOST_SHAPES = 12


@dataclass
class Learned:
    contract: Contract
    reference: Reference
    batches: int
    rows: int


def fingerprint(frame: pl.DataFrame) -> str:
    """The same for the same rows, whatever their order."""
    names = sorted(name for name in frame.columns if name != BATCH)
    texts = frame.select(
        pl.concat_str(pl.col(names).cast(pl.String).fill_null("\0"), separator="\1")
    )
    lines = sorted(texts.to_series().hash(seed=0).to_list())
    return hashlib.sha256(repr(lines).encode()).hexdigest()[:16]


def learn(
    paths: list[Path],
    name: str,
    rows: int,
    by: str | None = None,
    every: Every | None = None,
) -> Learned:
    frames = [(path.name, read(path)) for path in paths]
    whole = typed(_together(frames))
    batches = None
    if by:
        if by not in whole.columns:
            raise DriftgateError(f"there is no column {by}")
        is_time = type_name(whole.schema[by]) in {"date", "time"}
        batches = Batches(column=by, every=every or ("day" if is_time else "value"))
        whole = whole.with_columns(batches.key().fill_null("").alias(BATCH))
    return from_frame(whole, name, rows, batches)


def _together(frames: list[tuple[str, pl.DataFrame]]) -> pl.DataFrame:
    first = frames[0][1]
    for name, frame in frames[1:]:
        if set(frame.columns) != set(first.columns):
            odd = ", ".join(sorted(set(frame.columns) ^ set(first.columns)))
            raise DriftgateError(f"{name} has other columns than {frames[0][0]}: {odd}")
    parts = [frame.with_columns(pl.lit(name).alias(BATCH)) for name, frame in frames]
    try:
        return pl.concat([part.select(parts[0].columns) for part in parts], how="vertical_relaxed")
    except pl.exceptions.PolarsError as error:
        raise DriftgateError(f"the files do not fit together: {error}") from None


def from_frame(
    whole: pl.DataFrame, name: str, rows: int, batches: Batches | None = None
) -> Learned:
    if whole.is_empty():
        raise DriftgateError("the reference has no rows")
    parts = {str(key[0]): part for key, part in whole.partition_by(BATCH, as_dict=True).items()}
    kept = sample(((key, parts[key].drop(BATCH)) for key in sorted(parts)), rows)
    prints = {key: fingerprint(part) for key, part in parts.items()}
    reference = Reference(kept, prints)
    names = [column for column in whole.columns if column != BATCH]
    contract = Contract(
        name=name,
        reference=f"{name}.reference.parquet",
        batches=batches,
        rows=_rows([len(part) for part in parts.values()]),
        unique=_unique(whole, reference, list(parts.values())),
        columns={column: _rule(whole, column, reference) for column in names},
        always=relations.find(kept.drop(BATCH)),
    )
    return Learned(contract, reference, len(parts), len(whole))


def _rows(sizes: list[int]) -> Rows:
    if len(sizes) < 3:
        return Rows(min=1)
    return Rows(
        min=max(1, _round(min(sizes) / 2, math.floor)), max=_round(max(sizes) * 2, math.ceil)
    )


def _round(value: float, way: object) -> int:
    """Two digits are enough for a limit."""
    unit = 10 ** max(0, len(str(int(value))) - 2)
    result = value / unit
    return int((math.floor(result) if way is math.floor else math.ceil(result)) * unit)


def _rule(whole: pl.DataFrame, name: str, reference: Reference) -> ColumnRule:
    values, kind = whole[name], reference.kinds[name]
    rule = ColumnRule(type=type_name(values.dtype))
    rule.empty = _empty(whole, name)
    filled = values.drop_nulls()
    if filled.is_empty():
        return rule
    if kind is Kind.number:
        numbers = filled.cast(pl.Float64)
        low, high = _float(numbers.min()), _float(numbers.max())
        rule.min = 0 if low >= 0 else -_beyond(-low)
        rule.max = _beyond(high) if high > 0 else 0
    elif kind is Kind.time:
        far = whole.select(days_from_middle(pl.col(name)).over(BATCH).abs().max()).item()
        rule.days = float(max(2, math.ceil(_float(far) * 3)))
    elif kind is Kind.category and values.dtype == pl.String and len(filled) >= _ENOUGH:
        rule.values = _closed(whole.select(BATCH, pl.col(name).alias("v")))
    elif kind is Kind.text and len(filled) >= _ENOUGH:
        shapes = _closed(whole.select(BATCH, shape_of(pl.col(name)).alias("v")))
        rule.shapes = shapes if shapes and len(shapes) <= _MOST_SHAPES else None
    return rule


def _float(value: object) -> float:
    return float(value) if isinstance(value, int | float) else 0.0


def _beyond(value: float) -> float:
    """Three times more than ever seen, as a round number."""
    if value <= 0:
        return 0
    unit = 10.0 ** math.floor(math.log10(value * 3))
    return float(f"{math.ceil(value * 3 / unit) * unit:.6g}")


def _empty(whole: pl.DataFrame, name: str) -> float | Literal["never"]:
    shares = whole.group_by(BATCH).agg(pl.col(name).is_null().mean().alias("n"))["n"]
    most = _float(shares.max())
    if most == 0:
        return "never" if len(whole) >= _ENOUGH else 0.05
    return round(min(1.0, most * 1.5 + 0.02), 2)


def _same(counts: pl.Series) -> float:
    rows = int(counts.sum())
    return float((counts.cast(pl.Float64) * (counts - 1)).sum()) / max(1, rows * (rows - 1))


def _closed(table: pl.DataFrame) -> list[str] | None:
    """All values, if new ones have stopped to appear."""
    seen = (
        table.drop_nulls("v")
        .group_by("v")
        .agg(pl.col(BATCH).n_unique().alias("batches"), pl.len().alias("rows"))
    )
    once = seen.filter((pl.col("rows") < 5) | (pl.col("batches") < min(2, table[BATCH].n_unique())))
    return None if len(once) else sorted(seen["v"].to_list())


def _unique(
    whole: pl.DataFrame, reference: Reference, parts: list[pl.DataFrame]
) -> list[list[str]]:
    """The smallest sets of columns that never repeat inside of a batch."""
    names = [
        name
        for name, kind in reference.kinds.items()
        if kind in {Kind.text, Kind.category, Kind.time, Kind.number}
        and not whole.schema[name].is_float()
        and whole[name].null_count() == 0
    ]
    largest = max(parts, key=len)
    if len(largest) < _ENOUGH:
        return []
    counts = {name: largest[name].n_unique() for name in names}
    # The chance that two rows have the same value.
    same = {name: _same(whole[name].value_counts(name="n")["n"]) for name in names}

    def never_repeats(columns: list[str]) -> bool:
        return all(not part.select(columns).is_duplicated().any() for part in (largest, *parts))

    single = [name for name in names if counts[name] == len(largest) and never_repeats([name])]
    ids = [name for name in single if reference.kinds[name] is not Kind.time]
    if ids:
        return [[name] for name in ids]
    names.sort(key=lambda name: -counts[name])
    pairs = itertools.combinations(names[:8], 2)
    for one, two in pairs:
        # Two columns with many values never repeat together, and that means nothing.
        by_chance = sum(len(part) ** 2 / 2 for part in parts) * same[one] * same[two]
        if by_chance < 20:
            continue
        if never_repeats([one, two]):
            return [[one, two]]
    return []
