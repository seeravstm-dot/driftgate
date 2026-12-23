"""The rows a contract was learned from, and the distance of other rows to them."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import polars as pl

from driftgate.buckets import Aspect, Kind, aspects_of, kind_of
from driftgate.errors import DriftgateError
from driftgate.noise import Counts, Habit, moved, shares

BATCH = "__batch"
# With one file nobody knows what is normal. Its pieces show at least what is chance.
_PIECES = 8


@dataclass(frozen=True)
class Where:
    """A part of a table: the rows with these values, or the rows from a place on."""

    column: str = ""
    values: tuple[str, ...] = ()
    from_row: int = 0

    @property
    def mask(self) -> pl.Expr:
        if self.column:
            return pl.col(self.column).cast(pl.String).is_in(list(self.values))
        return pl.int_range(pl.len()) >= self.from_row

    @property
    def everything(self) -> bool:
        return not self.column and not self.from_row

    @property
    def text(self) -> str:
        if self.column:
            names = " or ".join(self.values)
            return f"where {self.column} is {names}"
        return f"from row {self.from_row + 1:,} on" if self.from_row else ""


EVERYWHERE = Where()


@dataclass(frozen=True)
class Gap:
    """One aspect of new rows next to the reference."""

    aspect: Aspect
    buckets: list[str]
    usual: Counts
    now: Counts
    limit: float
    typical: float = 0.0

    @cached_property
    def distance(self) -> float:
        return float(moved(self.now, self.usual))

    @property
    def wide(self) -> bool:
        return self.distance > self.limit

    @property
    def score(self) -> float:
        """1 is the end of what is normal."""
        return self.distance / max(self.limit, 1e-6)

    @property
    def unseen(self) -> float:
        """The share of rows in places where the reference has none at all."""
        return float(shares(self.now)[self.usual == 0].sum())

    @property
    def strange(self) -> bool:
        """Impossible values count, even if there are too few of them to move the picture."""
        rows = self.now[self.usual == 0].sum()
        return self.wide or (rows >= 10 and self.unseen >= 0.01)

    def moves(self) -> list[tuple[str, float, float]]:
        """Buckets with their share before and now, the largest changes first."""
        usual, now = shares(self.usual), shares(self.now)
        order = np.argsort(-np.abs(now - usual))
        return [(self.buckets[i], float(usual[i]), float(now[i])) for i in order]


class Reference:
    def __init__(self, frame: pl.DataFrame, prints: dict[str, str] | None = None) -> None:
        if BATCH not in frame.columns:
            frame = frame.with_columns(pl.lit("").alias(BATCH))
        if frame[BATCH].n_unique() < 2:
            pieces = pl.int_range(pl.len()).shuffle(seed=7) % _PIECES
            frame = frame.with_columns(pieces.cast(pl.String).alias(BATCH))
            self.batches = 1
        else:
            self.batches = frame[BATCH].n_unique()
        self.frame = frame
        self.prints = prints or {}
        self.kinds = {name: kind_of(frame[name]) for name in frame.columns if name != BATCH}
        self._aspects: dict[str, list[Aspect]] = {}
        self._labels: dict[tuple[str, str], pl.Series] = {}
        self._habits: dict[tuple[str, str, Where, bool], tuple[list[str], Habit]] = {}

    def prints_of(self, fingerprint: str) -> str | None:
        """The batch of the reference with exactly these rows."""
        return next((name for name, one in self.prints.items() if one == fingerprint), None)

    def aspects(self, column: str) -> list[Aspect]:
        if column not in self._aspects:
            found = aspects_of(column, self.frame[column], self.kinds[column])
            self._aspects[column] = found
        return self._aspects[column]

    def categories(self) -> list[str]:
        """Columns that split the rows into a few groups."""
        return [
            name
            for name, kind in self.kinds.items()
            if kind is Kind.category or (kind is Kind.number and self._few_numbers(name))
        ]

    def different(self, name: str) -> int:
        return self.frame[name].n_unique()

    def _few_numbers(self, name: str) -> bool:
        return self.frame[name].dtype.is_integer() and self.frame[name].n_unique() <= 12

    def rows(self, where: Where) -> pl.DataFrame:
        return self.frame.filter(where.mask.fill_null(False)) if where.column else self.frame

    def labelled(self, aspect: Aspect) -> pl.Series:
        key = (aspect.column, aspect.name)
        if key not in self._labels:
            bucket = aspect.bucket()
            if aspect.name == "span":
                bucket = bucket.over(BATCH)
            self._labels[key] = self.frame.select(bucket.alias("b")).to_series()
        return self._labels[key]

    def habit(
        self, aspect: Aspect, where: Where = EVERYWHERE, inside: bool = True
    ) -> tuple[list[str], Habit]:
        """Counts for every batch, for all rows, for a part of them, or for the rest."""
        key = (aspect.column, aspect.name, where, inside)
        if key not in self._habits:
            table = pl.DataFrame({"g": self.frame[BATCH], "b": self.labelled(aspect)})
            if where.column:
                mask = self.frame.select(where.mask.fill_null(False)).to_series()
                table = table.filter(mask if inside else ~mask)
            buckets, counts = _count(table)
            self._habits[key] = (buckets, Habit(counts))
        return self._habits[key]

    def gap(
        self,
        aspect: Aspect,
        rows: pl.DataFrame,
        where: Where = EVERYWHERE,
        inside: bool = True,
    ) -> Gap:
        """The distance of rows to the reference. `where` chooses the rows to compare with."""
        labels = rows.select(aspect.bucket().alias("b"))
        return self.gap_of(aspect, labels["b"], where, inside)

    def gaps(
        self, aspects: list[Aspect], rows: pl.DataFrame, where: Where = EVERYWHERE
    ) -> list[Gap]:
        """The same for many aspects, all of them in one parallel step."""
        if rows.is_empty() or not aspects:
            return [self.gap(aspect, rows, where) for aspect in aspects]
        counts = rows.select(
            aspect.bucket().alias("b").value_counts(name="n").implode().alias(str(i))
            for i, aspect in enumerate(aspects)
        ).row(0)
        return [
            self._gap(aspect, {item["b"]: item["n"] for item in found}, where)
            for aspect, found in zip(aspects, counts, strict=True)
        ]

    def gap_of(
        self, aspect: Aspect, labels: pl.Series, where: Where = EVERYWHERE, inside: bool = True
    ) -> Gap:
        found = dict(labels.value_counts(name="n").iter_rows()) if len(labels) else {}
        return self._gap(aspect, found, where, inside)

    def _gap(self, aspect: Aspect, found: dict[str, int], where: Where, inside: bool = True) -> Gap:
        known, habit = self.habit(aspect, where, inside)
        rows = sum(found.values())
        extra = [name for name in found if name not in set(known)]
        now = np.array([found.get(name, 0) for name in (*known, *extra)], dtype=np.float64)
        usual = np.concatenate([habit.total, np.zeros(len(extra))])
        return Gap(
            aspect,
            [*known, *extra],
            usual,
            now,
            habit.limit(rows),
            habit.typical(rows),
        )

    def unusual(self) -> list[tuple[str, str, float, float]]:
        """Batches of the reference that would not pass if they were new."""
        found = []
        for column in self.kinds:
            for aspect in self.aspects(column):
                _, habit = self.habit(aspect)
                names = sorted(self.frame[BATCH].unique())
                if len(names) < 4 or len(habit.distances) != len(names):
                    continue
                order = np.argsort(habit.distances)
                top, next_one = habit.distances[order[-1]], habit.distances[order[-2]]
                if top > next_one * 1.5 + 0.05:
                    found.append((names[order[-1]], aspect.title, float(top), float(next_one)))
        return found


def _count(table: pl.DataFrame) -> tuple[list[str], Counts]:
    long = table.group_by("g", "b").len()
    batches = {name: i for i, name in enumerate(sorted(long["g"].unique()))}
    buckets = {name: i for i, name in enumerate(sorted(long["b"].unique()))}
    counts = np.zeros((max(1, len(batches)), len(buckets)), dtype=np.float64)
    for batch, bucket, rows in long.iter_rows():
        counts[batches[batch], buckets[bucket]] = rows
    return list(buckets), counts


def sample(frames: Iterable[tuple[str, pl.DataFrame]], rows: int) -> pl.DataFrame:
    """The same number of rows from every batch, chosen by chance but always the same."""
    parts = list(frames)
    each = max(200, rows // max(1, len(parts)))
    chosen = []
    for name, frame in parts:
        if len(frame) > each:
            keep = pl.int_range(pl.len()).shuffle(seed=1) < each
            frame = frame.filter(keep)
        chosen.append(frame.with_columns(pl.lit(name).alias(BATCH)))
    return pl.concat(chosen, how="vertical_relaxed")


def save(reference: Reference, path: Path) -> None:
    reference.frame.write_parquet(path, metadata={"driftgate": json.dumps(reference.prints)})


def load(path: Path) -> Reference:
    try:
        frame = pl.read_parquet(path)
        prints = json.loads(pl.read_parquet_metadata(path).get("driftgate", "{}"))
    except FileNotFoundError:
        raise DriftgateError(f"{path} is missing, it belongs to the contract") from None
    except (OSError, pl.exceptions.PolarsError, ValueError) as error:
        raise DriftgateError(f"cannot read {path}: {error}") from None
    if BATCH not in frame.columns:
        raise DriftgateError(f"{path} was not written by driftgate learn")
    return Reference(frame, prints)
