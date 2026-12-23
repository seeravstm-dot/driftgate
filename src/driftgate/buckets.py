"""Turns every column into a few buckets, so that all columns can be compared in one unit.

The unit is the share of rows that are not in the bucket where they used to be. It means the
same for prices, countries and timestamps, and it does not need a table of thresholds.
"""

from __future__ import annotations

import datetime as dt
import itertools
import math
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
import polars as pl

NULL = "(empty)"
NEW = "(new) "
# A value that fills at least this share of the rows gets a bucket of its own.
_COMMON = 0.02
_BINS = 20
# A column with more different values than this is not a category.
_CATEGORIES = 60
_DAY = 86_400_000_000


class Kind(StrEnum):
    number = "number"
    category = "category"
    text = "text"
    time = "time"
    other = "other"


def kind_of(values: pl.Series) -> Kind:
    """What a column is, from its type and from how often its values repeat."""
    dtype = values.dtype
    if dtype == pl.Boolean or isinstance(dtype, pl.Enum | pl.Categorical):
        return Kind.category
    if dtype.is_numeric():
        return Kind.number
    if dtype == pl.Date or isinstance(dtype, pl.Datetime):
        return Kind.time
    if dtype != pl.String:
        return Kind.other
    filled = values.drop_nulls()
    different = filled.n_unique()
    few = different <= _CATEGORIES and different <= max(2, len(filled) / 10)
    return Kind.category if few else Kind.text


def shape_of(text: pl.Expr) -> pl.Expr:
    """The look of a text: `N14228` becomes `A9`, `jo.doe@x.org` becomes `a.a@a.a`."""
    return (
        text.str.replace_all(r"\p{Lu}+", "A")
        .str.replace_all(r"\p{Ll}+", "a")
        .str.replace_all(r"[0-9]+", "9")
        .str.replace_all(r"\s", "_")
        .str.slice(0, 40)
    )


def hour_of(time: pl.Expr) -> pl.Expr:
    return time.dt.hour() + time.dt.minute() / 60


def days_from_middle(time: pl.Expr) -> pl.Expr:
    """How far a date is from the middle of its file. Files move on, their span does not."""
    stamps = time.cast(pl.Datetime("us")).cast(pl.Int64)
    return (stamps - stamps.quantile(0.5, "lower")) / _DAY


def decimals_of(number: pl.Expr) -> pl.Expr:
    """How many digits after the point are used, up to 4."""
    found = pl.lit(4)
    for digits in range(3, -1, -1):
        scaled = number.abs() * 10**digits
        whole = (scaled - scaled.round()).abs() <= 1e-6 * pl.max_horizontal(scaled, pl.lit(1.0))
        found = pl.when(whole).then(digits).otherwise(found)
    return pl.when(number.is_null()).then(None).otherwise(found)


@dataclass(frozen=True)
class Aspect:
    """One way to look at a column, learned from the reference."""

    column: str
    name: str
    kind: Kind
    # Values with a bucket of their own, and the borders of the buckets between them.
    common: tuple[object, ...] = ()
    edges: tuple[float, ...] = ()
    labels: tuple[str, ...] = field(default=(), compare=False)

    @property
    def title(self) -> str:
        return self.column if self.name == "values" else f"{self.column} ({self.name})"

    @property
    def numeric(self) -> bool:
        return self.kind in {Kind.number, Kind.time}

    def place(self, label: str) -> tuple[float, int]:
        """Where a bucket belongs on a line from small to large."""
        i = self.labels.index(label)
        if i < len(self.common):
            return float(str(self.common[i])), 0
        i -= len(self.common)
        return (self.edges[i - 1], 1) if i else (-math.inf, 1)

    def source(self) -> pl.Expr:
        """The values that are put into buckets."""
        values = pl.col(self.column)
        match self.name:
            case "decimals":
                return decimals_of(values).cast(pl.String)
            case "length":
                return values.cast(pl.String).str.len_chars().cast(pl.Float64)
            case "shape":
                return shape_of(values.cast(pl.String))
            case "time of day":
                return hour_of(values)
            case "span":
                return days_from_middle(values)
            case _ if self.kind is Kind.number:
                return values.cast(pl.Float64).fill_nan(None)
            case _:
                return values.cast(pl.String)

    def bucket(self) -> pl.Expr:
        """An expression with the name of the bucket for every row."""
        values = self.source()
        if self.numeric:
            place = pl.lit(0, pl.Int32)
            for edge in self.edges:
                place = place + (values > edge).cast(pl.Int32)
            ranges = list(self.labels[len(self.common) :])
            found = place.replace_strict(
                list(range(len(ranges))), ranges, default=None, return_dtype=pl.String
            )
            for value, label in zip(self.common, self.labels, strict=False):
                found = pl.when(values == value).then(pl.lit(label)).otherwise(found)
        else:
            found = (
                pl.when(values.is_in(list(self.labels)))
                .then(values)
                .otherwise(pl.concat_str(pl.lit(NEW), values))
            )
        return pl.when(values.is_null()).then(pl.lit(NULL)).otherwise(found)


_SPANS = (1.5, 7.5, 30.5, 100.5, 400.5)


def _span(column: str, kind: Kind) -> Aspect:
    """The same steps for all dates, because the middle of a file moves by a day or two."""
    names = ("a day", "a week", "a month", "100 days", "400 days")
    earlier = [f"more than {names[-1]} before the middle"]
    earlier += [f"{two} to {one} before" for one, two in itertools.pairwise(reversed(names))]
    later = [f"{one} to {two} after" for one, two in itertools.pairwise(names)]
    labels = (*earlier, "within a day", *later, f"more than {names[-1]} after the middle")
    edges = (*(-edge for edge in reversed(_SPANS)), *_SPANS)
    return Aspect(column, "span", kind, edges=edges, labels=labels)


def number(value: float) -> str:
    """A number as a person would write it."""
    if value == 0:
        return "0"
    if float(value).is_integer() and abs(value) < 1e15:
        return f"{int(value)}"
    digits = max(0, 3 - math.floor(math.log10(abs(value))))
    text = f"{value:.{min(digits, 8)}f}"
    text = text.rstrip("0").rstrip(".") if "." in text else text
    return "0" if text == "-0" else text


def clock(hours: float) -> str:
    minutes = max(0, round(hours * 60))
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _numeric(column: str, name: str, kind: Kind, values: pl.Series) -> Aspect:
    filled = values.drop_nulls().cast(pl.Float64)
    counts = filled.value_counts(sort=True, name="n")
    total = max(1, len(filled))
    few = len(counts) <= _BINS
    common = sorted(
        value for value, n in counts.head(200).iter_rows() if few or n / total >= _COMMON
    )
    rest = filled.filter(~filled.is_in(common)).to_numpy()
    edges: list[float] = []
    if len(rest):
        bins = max(1, min(_BINS, round(_BINS * len(rest) / total), len(rest) // 20))
        inner = np.quantile(rest, np.linspace(0, 1, bins + 1))
        edges = sorted({float(edge) for edge in inner[1:-1]})
        # One bucket on each side for what was never seen.
        edges = [math.nextafter(float(rest.min()), -math.inf), *edges, float(rest.max())]
    elif common:
        edges = [math.nextafter(common[0], -math.inf), common[-1]]
    show = clock if name == "time of day" else number
    borders = [show(edge) for edge in edges]
    ranges = [f"{one} to {two}" for one, two in itertools.pairwise(borders)]
    names = [f"under {borders[0]}", *ranges, f"over {borders[-1]}"] if borders else [NULL]
    return Aspect(
        column,
        name,
        kind,
        tuple(common),
        tuple(edges),
        (*(show(value) for value in common), *names),
    )


def _named(column: str, name: str, kind: Kind, values: pl.Series, limit: int) -> Aspect:
    counts = values.drop_nulls().value_counts(sort=True, name="n").head(limit)
    return Aspect(column, name, kind, labels=tuple(counts.to_series(0).cast(pl.String)))


def aspects_of(column: str, values: pl.Series, kind: Kind) -> list[Aspect]:
    """The ways to look at a column that make sense for its kind."""
    frame = pl.DataFrame({column: values})

    def seen(aspect: Aspect) -> pl.Series:
        return frame.select(aspect.source().alias("v")).to_series()

    match kind:
        case Kind.number:
            main = Aspect(column, "values", kind)
            found = [_numeric(column, "values", kind, seen(main))]
            if values.dtype.is_float():
                digits = Aspect(column, "decimals", Kind.category)
                found.append(_named(column, "decimals", Kind.category, seen(digits), 5))
            return found
        case Kind.category:
            main = Aspect(column, "values", kind)
            return [_named(column, "values", kind, seen(main), _CATEGORIES)]
        case Kind.text:
            main = Aspect(column, "shape", Kind.category)
            length = Aspect(column, "length", kind)
            return [
                _named(column, "shape", Kind.category, seen(main), _CATEGORIES),
                _numeric(column, "length", Kind.number, seen(length)),
            ]
        case Kind.time:
            found = [_span(column, kind)]
            if isinstance(values.dtype, pl.Datetime) and (values.dt.time() != dt.time()).any():
                hours = Aspect(column, "time of day", kind)
                found.append(_numeric(column, "time of day", kind, seen(hours)))
            return found
        case _:
            return []
