"""Gives a new file the columns and types of the contract, and notes what had to be done for it."""

from __future__ import annotations

import difflib
from collections.abc import Iterator
from dataclasses import dataclass

import polars as pl

from driftgate.causes import Fix
from driftgate.contract import DTYPES, ColumnRule, Contract
from driftgate.files import cast_text, filled
from driftgate.reference import Gap, Reference

_DATES = (
    ("%d.%m.%Y", "31.12.2026"),
    ("%d/%m/%Y", "31/12/2026"),
    ("%m/%d/%Y", "12/31/2026"),
    ("%d-%m-%Y", "31-12-2026"),
    ("%m-%d-%Y", "12-31-2026"),
    ("%Y/%m/%d", "2026/12/31"),
    ("%Y%m%d", "20261231"),
    ("%d %b %Y", "31 Dec 2026"),
    ("%b %d, %Y", "Dec 31, 2026"),
)
_CLOCKS = (("", ""), (" %H:%M:%S", " 23:59:59"), (" %H:%M", " 23:59"))


@dataclass(frozen=True)
class Change:
    """Something that was needed to read the file as the contract says."""

    rule: str
    column: str
    text: str
    error: bool = True
    # Rows that cannot be read even so.
    rows: int = 0
    share: float = 0.0
    examples: tuple[str, ...] = ()
    fix: Fix | None = None
    renamed: tuple[str, str] | None = None
    before: str = ""


def fit(
    frame: pl.DataFrame, contract: Contract, reference: Reference
) -> tuple[pl.DataFrame, list[Change]]:
    changes: list[Change] = []
    frame, renamed = _rename(frame, contract, reference)
    changes += renamed
    for name, rule in contract.columns.items():
        if name not in frame.columns:
            if not rule.optional:
                changes.append(Change("missing-column", name, f"there is no column {name}"))
            continue
        frame, change = _retype(frame, name, rule, reference)
        if change:
            changes.append(change)
    for name in frame.columns:
        if name not in contract.columns:
            text = f"{name} is a new column"
            changes.append(Change("new-column", name, text, error=False))
    return frame, changes


def closeness(frame: pl.DataFrame, name: str, reference: Reference) -> tuple[float, bool]:
    """How far a column is from the reference, and whether that is normal."""
    gaps = [reference.gap(aspect, frame) for aspect in reference.aspects(name)]
    return _worst(gaps)


def _worst(gaps: list[Gap]) -> tuple[float, bool]:
    if not gaps:
        return 0.0, True
    return max(gap.distance for gap in gaps), not any(gap.wide for gap in gaps)


def _plain(name: str) -> str:
    return "".join(letter for letter in name.casefold() if letter.isalnum())


def _rename(
    frame: pl.DataFrame, contract: Contract, reference: Reference
) -> tuple[pl.DataFrame, list[Change]]:
    """A column that is missing and one that is new can be the same column."""
    missing = [name for name in contract.columns if name not in frame.columns]
    extra = [name for name in frame.columns if name not in contract.columns]
    changes = []
    for name in missing:
        options = []
        for new in extra:
            trial = frame.select(pl.col(new).alias(name))
            trial, change = _retype(trial, name, contract.columns[name], reference)
            if change and change.rows:
                continue
            distance, normal = closeness(trial, name, reference)
            alike = difflib.SequenceMatcher(None, _plain(name), _plain(new)).ratio()
            if (normal and _telling(reference, name)) or alike > 0.8:
                options.append((distance - alike / 2, new, distance))
        if not options:
            continue
        _, new, distance = min(options)
        extra.remove(new)
        frame = frame.rename({new: name})
        text = (
            f"the column {name} is called {new} now, {1 - distance:.0%} of the rows are as before"
        )
        changes.append(Change("renamed-column", name, text, renamed=(new, name)))
    return frame, changes


def _telling(reference: Reference, name: str) -> bool:
    """A constant or a yes/no column looks like many others, names do not."""
    different = reference.frame[name].n_unique()
    return different > 5 or (different > 1 and reference.frame.schema[name] == pl.String)


def _retype(
    frame: pl.DataFrame, name: str, rule: ColumnRule, reference: Reference
) -> tuple[pl.DataFrame, Change | None]:
    dtype, wanted = frame.schema[name], DTYPES.get(rule.type)
    if wanted is None or dtype == wanted:
        return frame, None
    if dtype == pl.String:
        return _from_text(frame, name, rule, wanted, reference)
    if isinstance(wanted, type) and wanted in {pl.Int64, pl.Float64} and dtype.is_numeric():
        return _number(frame, name, rule)
    if rule.type in {"date", "time"} and dtype.is_temporal():
        return frame.with_columns(pl.col(name).cast(wanted)), None
    if rule.type in {"date", "time"} and dtype.is_numeric():
        found = _best(frame, name, rule, _from_count(name, wanted), reference)
        if found:
            return found
    if rule.type == "text":
        return frame.with_columns(pl.col(name).cast(pl.String)), None
    text = f"{name} should be {rule.type}, but the file has {dtype}"
    back = frame.with_columns(pl.col(name).cast(wanted, strict=False))
    lost = back[name].null_count() - frame[name].null_count()
    return back, Change("type", name, text, rows=lost, share=lost / max(1, len(frame)))


def _number(frame: pl.DataFrame, name: str, rule: ColumnRule) -> tuple[pl.DataFrame, Change | None]:
    values = frame[name].cast(pl.Float64)
    if rule.type == "number":
        return frame.with_columns(values), None
    odd = (values != values.round()).fill_null(False)
    if odd.any():
        rows = int(odd.sum())
        text = f"{name} should be whole numbers"
        examples = tuple(str(value) for value in values.filter(odd).head(3))
        change = Change("type", name, text, rows=rows, share=rows / len(frame), examples=examples)
        return frame.with_columns(values), change
    return frame.with_columns(values.cast(pl.Int64, strict=False)), None


_Way = tuple[str, pl.Expr, str]


def _from_text(
    frame: pl.DataFrame,
    name: str,
    rule: ColumnRule,
    wanted: pl.DataType | type[pl.DataType],
    reference: Reference,
) -> tuple[pl.DataFrame, Change | None]:
    plain = cast_text(pl.col(name), wanted).alias(name)
    unread = (
        frame.select((plain.is_null() & filled(pl.col(name)).is_not_null()).alias("x"))
        .to_series()
        .fill_null(False)
    )
    if not unread.any():
        return frame.with_columns(plain), None
    ways = _as_number(name) if rule.type in {"integer", "number"} else _as_time(name, wanted)
    if rule.type != "boolean":
        found = _best(frame, name, rule, ways, reference, plain)
        if found:
            return found
    rows = int(unread.sum())
    numbered = frame.with_row_index("n", offset=1).filter(unread).select("n", name).head(3)
    change = Change(
        "type",
        name,
        f"{name} should be {rule.type}",
        rows=rows,
        share=rows / len(frame),
        examples=tuple(f"row {n:,}: {value}" for n, value in numbered.iter_rows()),
    )
    return frame.with_columns(plain), change


def _best(
    frame: pl.DataFrame,
    name: str,
    rule: ColumnRule,
    ways: Iterator[_Way],
    reference: Reference,
    plain: pl.Expr | None = None,
) -> tuple[pl.DataFrame, Change] | None:
    """The way of reading a column that reads everything and gives the usual picture."""
    there = frame.select(filled(pl.col(name).cast(pl.String)).is_not_null().sum()).item()
    options = []
    for number, (text, way, code) in enumerate(ways):
        if rule.type == "integer":
            way = way.cast(pl.Int64, strict=False)
            code = f"{code}.cast(pl.Int64, strict=False)"
        back = frame.with_columns(way.alias(name))
        read = len(frame) - back[name].null_count()
        mixed = False
        if plain is not None and read < there:
            # Some rows can be as they should be.
            way = pl.coalesce(plain, way)
            code = f"pl.coalesce({_plainly(name, DTYPES[rule.type])}, {code})"
            back = frame.with_columns(way.alias(name))
            read, mixed = len(frame) - back[name].null_count(), True
        if read < there:
            continue
        distance, _ = closeness(back, name, reference)
        options.append((round(distance, 3), number, text, way, code, back, mixed))
    if not options:
        return None
    distance, _, text, way, code, back, mixed = min(options, key=lambda item: item[:2])
    before = str(frame[name].drop_nulls().head(1).item())
    where = "in some rows " if mixed else ""
    change = Change(
        "type",
        name,
        f"{name} is written differently {where}({text}), for example {before}",
        fix=Fix(name, way, code),
        before=before,
    )
    return back, change


def _plainly(name: str, dtype: pl.DataType | type[pl.DataType]) -> str:
    """The code that reads the rows that are written as always."""
    if dtype == pl.Date:
        return f"pl.col({name!r}).str.to_date('%Y-%m-%d', strict=False)"
    if isinstance(dtype, pl.Datetime):
        layout = "%Y-%m-%d %H:%M:%S%.f"
        return f"pl.col({name!r}).str.to_datetime({layout!r}, time_unit='us', strict=False)"
    return f"pl.col({name!r}).cast(pl.{dtype}, strict=False)"


def _as_number(name: str) -> Iterator[_Way]:
    col, code = pl.col(name), f"pl.col({name!r})"
    # First what stands around the number, because the E of EUR could be an exponent.
    around, inside = r"^[^0-9+-]+|[^0-9]+$", r"[^0-9.,eE+-]"
    clean = col.str.replace_all(around, "").str.replace_all(inside, "")
    pure = f"{code}.str.replace_all(r'{around}', '').str.replace_all(r'{inside}', '')"
    yield (
        "a unit, a currency or spaces in the number",
        clean.cast(pl.Float64, strict=False),
        f"{pure}.cast(pl.Float64, strict=False)",
    )
    comma = clean.str.replace_all(".", "", literal=True).str.replace(",", ".", literal=True)
    yield (
        "a comma instead of the decimal point",
        comma.cast(pl.Float64, strict=False),
        f"{pure}.str.replace_all('.', '', literal=True)"
        ".str.replace(',', '.', literal=True).cast(pl.Float64, strict=False)",
    )
    yield (
        "commas between the thousands",
        clean.str.replace_all(",", "", literal=True).cast(pl.Float64, strict=False),
        f"{pure}.str.replace_all(',', '', literal=True).cast(pl.Float64, strict=False)",
    )


def _as_time(name: str, wanted: pl.DataType | type[pl.DataType]) -> Iterator[_Way]:
    code = f"pl.col({name!r})"
    kind = "pl.Date" if wanted == pl.Date else "pl.Datetime('us')"
    for clock, shown_clock in _CLOCKS:
        for day, shown in _DATES:
            layout = day + clock
            text = pl.col(name).str.strip_chars()
            if clock:
                parsed = text.str.to_datetime(layout, time_unit="us", strict=False)
            else:
                parsed = text.str.to_date(layout, strict=False)
            how = f"{code}.str.strptime({kind}, {layout!r}, strict=False)"
            yield f"as in {shown}{shown_clock}", parsed.cast(wanted), how
    yield from _from_count(name, wanted)


def _from_count(name: str, wanted: pl.DataType | type[pl.DataType]) -> Iterator[_Way]:
    """Seconds since 1970, or the days that a spreadsheet counts."""
    count = pl.col(name).cast(pl.Float64, strict=False)
    code = f"pl.col({name!r}).cast(pl.Float64, strict=False)"
    date = ".cast(pl.Date)" if wanted == pl.Date else ""
    for text, size in (("seconds since 1970", 1e6), ("milliseconds since 1970", 1e3)):
        stamp = (count * size).cast(pl.Int64, strict=False).cast(pl.Datetime("us")).cast(wanted)
        yield (
            text,
            stamp,
            f"({code} * {size:.0f}).cast(pl.Int64, strict=False).cast(pl.Datetime('us')){date}",
        )
    days = (
        ((count - 25_569) * 86_400_000_000)
        .round(0)
        .cast(pl.Int64, strict=False)
        .cast(pl.Datetime("us"))
    )
    how = f"(({code} - 25569) * 86400000000).round(0)"
    how += f".cast(pl.Int64, strict=False).cast(pl.Datetime('us')){date}"
    yield "the days that Excel counts", days.cast(wanted), how
