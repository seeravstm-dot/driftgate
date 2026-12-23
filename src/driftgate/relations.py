"""Finds rules between columns: totals that add up, dates that come in order.

A rule is written as an SQL condition, so that people can read it, change it and add their own.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator

import numpy as np
import polars as pl
from numpy.typing import NDArray

Floats = NDArray[np.float64]

_ROWS = 20_000
_FIRST = 200
# A rule needs this many rows with a value in every column that takes part.
_ENOUGH = 100
_MOST_COLUMNS = 16


def quoted(name: str) -> str:
    plain = name.isidentifier() and name.isascii() and name.lower() not in _WORDS
    return name if plain else '"' + name.replace('"', '""') + '"'


_WORDS = {"select", "from", "where", "order", "group", "by", "and", "or", "not", "in", "is", "as"}
_WORDS |= {"case", "when", "then", "else", "end", "null", "true", "false", "between", "like"}
_WORDS |= {"date", "time", "timestamp", "interval", "left", "right", "to", "limit", "user", "all"}


def find(frame: pl.DataFrame) -> list[str]:
    """Conditions that hold in every row and are not true by accident."""
    rows = frame.sample(_ROWS, seed=3) if len(frame) > _ROWS else frame
    if len(rows) < _ENOUGH:
        return []
    numbers = {
        name: rows[name].cast(pl.Float64).to_numpy()
        for name, dtype in rows.schema.items()
        if dtype.is_numeric() and rows[name].n_unique() > 2
    }
    times = {
        name: rows[name].cast(pl.Datetime("us")).cast(pl.Int64).cast(pl.Float64).to_numpy()
        for name, dtype in rows.schema.items()
        if dtype == pl.Date or isinstance(dtype, pl.Datetime)
    }
    names = list(numbers)[:_MOST_COLUMNS]
    found: list[str] = []
    explained: set[frozenset[str]] = set()
    for result, one, sign, two in _sums(names):
        columns = frozenset((result, one, two))
        if columns not in explained and _equal(
            numbers[result], numbers[one], numbers[two], sign, _step(rows[result])
        ):
            explained.add(columns)
            found.append(_sum(rows, result, one, sign, two))
    for group in (numbers, times):
        found += _orders(group, explained)
    return found


def _sums(names: list[str]) -> Iterator[tuple[str, str, str, str]]:
    for result in names:
        others = [name for name in names if name != result]
        for one, two in itertools.combinations(others, 2):
            yield result, one, "*", two
            yield result, one, "+", two


def _step(values: pl.Series) -> float:
    """Half of the last digit that is written, for example 0.005 for prices."""
    if values.dtype.is_integer():
        return 0.0
    filled = values.drop_nulls().head(2000).to_numpy()
    for digits in range(5):
        if np.allclose(filled, np.round(filled, digits), rtol=0, atol=1e-9):
            return float(0.5 * 10.0**-digits)
    return float(np.nanmedian(np.abs(filled)) * 1e-6) if len(filled) else 0.0


def _equal(result: Floats, one: Floats, two: Floats, sign: str, step: float) -> bool:
    def fits(rows: slice) -> bool:
        a, b, c = result[rows], one[rows], two[rows]
        there = np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
        if there.sum() < min(_ENOUGH, len(a) // 4 or 1):
            return False
        a, b, c = a[there], b[there], c[there]
        # 0 = 0 + 0 proves nothing.
        telling = (b != 0) & (c != 0) & ~((sign == "*") & ((np.abs(b) == 1) | (np.abs(c) == 1)))
        if telling.sum() < max(10, 0.02 * len(a)) or len(np.unique(a[telling])) < 5:
            return False
        value = b * c if sign == "*" else b + c
        return bool((np.abs(a - value) <= step * 1.02 + 1e-9 * np.abs(a)).all())

    return fits(slice(0, _FIRST)) and fits(slice(None))


def _sum(rows: pl.DataFrame, result: str, one: str, sign: str, two: str) -> str:
    a, b, c = quoted(result), quoted(one), quoted(two)
    step = _step(rows[result])
    if step == 0:
        return f"{a} = {b} {sign} {c}"
    return f"ABS({a} - ({b} {sign} {c})) < {step * 1.1:g}"


def _orders(group: dict[str, Floats], explained: set[frozenset[str]]) -> Iterator[str]:
    """`a <= b`, if it is close enough to be on purpose."""
    pairs = []
    for one, two in itertools.permutations(list(group)[:_MOST_COLUMNS], 2):
        if any({one, two} <= columns for columns in explained):
            continue
        a, b = group[one], group[two]
        there = np.isfinite(a) & np.isfinite(b)
        if there.sum() < _ENOUGH or not (a[there] <= b[there]).all():
            continue
        # The ranges have to overlap, otherwise 3 <= 1000 would be a rule.
        overlap = np.mean(b[there] <= np.quantile(a[there], 0.9))
        if overlap >= 0.2 and (a[there] < b[there]).any():
            pairs.append((one, two))
    for one, two in pairs:
        between = any((one, x) in pairs and (x, two) in pairs for x in group)
        if not between:
            yield f"{quoted(one)} <= {quoted(two)}"
