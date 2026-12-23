"""Checks the rules of a contract row by row, and says which rows break them."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import polars as pl

from driftgate.buckets import days_from_middle, number, shape_of
from driftgate.contract import ColumnRule, Contract

_EXAMPLES = 3


@dataclass(frozen=True)
class Broken:
    """One rule that does not hold."""

    rule: str
    columns: tuple[str, ...]
    text: str
    rows: int = 0
    share: float = 0.0
    examples: tuple[str, ...] = ()

    @property
    def key(self) -> tuple[str, tuple[str, ...]]:
        return self.rule, self.columns


def check(frame: pl.DataFrame, contract: Contract) -> list[Broken]:
    if frame.is_empty():
        return [Broken("rows", (), "there are no rows")]
    found = [*_size(frame, contract), *_unique(frame, contract)]
    for name, rule in contract.columns.items():
        if name in frame.columns:
            found += _column(frame, name, rule)
    found += _empty(frame, contract)
    for condition in contract.always:
        found += _always(frame, condition)
    return found


def _size(frame: pl.DataFrame, contract: Contract) -> Iterator[Broken]:
    least, most = contract.rows.min, contract.rows.max
    if least is not None and len(frame) < least:
        yield Broken("rows", (), f"only {len(frame):,} rows, {least:,} is the least")
    if most is not None and len(frame) > most:
        yield Broken("rows", (), f"{len(frame):,} rows, {most:,} is the most")


def _unique(frame: pl.DataFrame, contract: Contract) -> Iterator[Broken]:
    for key in contract.unique:
        if not set(key) <= set(frame.columns):
            continue
        again = frame.select(key).is_duplicated() & ~frame.select(key[0]).to_series().is_null()
        rows = int(again.sum())
        if rows:
            names = " and ".join(key)
            text = f"{names} should be different in every row"
            yield _broken(
                frame, "unique", tuple(key), text, again, pl.concat_str(key, separator=", ")
            )


def _empty(frame: pl.DataFrame, contract: Contract) -> Iterator[Broken]:
    """Columns that are empty in the same rows are one finding."""
    groups: list[tuple[pl.Series, list[str]]] = []
    for name, rule in contract.columns.items():
        if name not in frame.columns:
            continue
        empty = frame[name].is_null()
        if frame[name].null_count() <= rule.most_empty * len(frame):
            continue
        for mask, names in groups:
            if int((mask & empty).sum()) >= 0.9 * int((mask | empty).sum()):
                names.append(name)
                break
        else:
            groups.append((empty, [name]))
    for mask, names in groups:
        first = names[0]
        rule = contract.columns[first]
        if len(names) > 1:
            shown = ", ".join(names[:4]) + (f" and {len(names) - 4} more" if len(names) > 4 else "")
            text = f"{shown} are empty in the same rows"
        elif rule.empty == "never":
            text = f"{first} must not be empty"
        else:
            text = f"{first} may be empty in {rule.most_empty:.0%} of the rows"
        yield _broken(frame, "empty", tuple(names), text, mask, None)


def _column(frame: pl.DataFrame, name: str, rule: ColumnRule) -> Iterator[Broken]:
    values = pl.col(name)
    checks: list[tuple[str, str, pl.Expr]] = []
    if frame.schema[name].is_numeric():
        if rule.min is not None:
            checks.append(("range", f"{name} is less than {number(rule.min)}", values < rule.min))
        if rule.max is not None:
            checks.append(("range", f"{name} is more than {number(rule.max)}", values > rule.max))
    if rule.days is not None and frame.schema[name].is_temporal():
        far = days_from_middle(values).abs() > rule.days
        text = f"{name} is more than {number(rule.days)} days away from the other rows"
        checks.append(("range", text, far))
    if rule.values is not None:
        unknown = ~values.cast(pl.String).is_in(rule.values)
        checks.append(("value", f"{name} has a value that is not in the contract", unknown))
    if rule.shapes is not None and frame.schema[name] == pl.String:
        odd = ~shape_of(values).is_in(rule.shapes)
        shown = " or ".join(rule.shapes[:4]) + (" ..." if len(rule.shapes) > 4 else "")
        checks.append(("shape", f"{name} does not look like {shown}", odd))
    for kind, text, condition in checks:
        bad = frame.select(condition.fill_null(False).alias("x")).to_series()
        if bad.any():
            yield _broken(frame, kind, (name,), text, bad, values.cast(pl.String))


def _always(frame: pl.DataFrame, condition: str) -> Iterator[Broken]:
    expr = pl.sql_expr(condition)
    columns = tuple(dict.fromkeys(expr.meta.root_names()))
    if not set(columns) <= set(frame.columns):
        return
    try:
        bad = frame.select((~expr).fill_null(False).alias("x")).to_series()
    except pl.exceptions.PolarsError as error:
        yield Broken("always", columns, f"{condition} cannot be checked: {error}")
        return
    if bad.any():
        shown = pl.concat_str(
            [pl.concat_str(pl.lit(f"{name} "), pl.col(name).cast(pl.String)) for name in columns],
            separator=", ",
            ignore_nulls=True,
        )
        yield _broken(frame, "always", columns, f"{condition} is not true", bad, shown)


def _broken(
    frame: pl.DataFrame,
    rule: str,
    columns: tuple[str, ...],
    text: str,
    bad: pl.Series,
    shown: pl.Expr | None,
) -> Broken:
    rows = int(bad.sum())
    examples = []
    if shown is not None:
        first = (
            frame.select(pl.int_range(1, pl.len() + 1).alias("n"), shown.alias("v"))
            .filter(bad)
            .head(_EXAMPLES)
        )
        examples = [f"row {n:,}: {value}" for n, value in first.iter_rows()]
    return Broken(rule, columns, text, rows, rows / len(frame), tuple(examples))
