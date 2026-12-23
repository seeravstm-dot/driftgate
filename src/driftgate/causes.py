"""Guesses what happened to a column, and believes a guess only if it can be shown.

A guess that can be turned back is turned back: when a price divided by 100 looks like the
reference again, it was multiplied by 100. A guess that cannot is played with the reference:
when rounding the old values gives the new picture, the new ones were rounded.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import polars as pl
from numpy.typing import NDArray

from driftgate.buckets import NEW, NULL, Kind, decimals_of, number
from driftgate.letters import repair_letters
from driftgate.noise import moved
from driftgate.reference import EVERYWHERE, Gap, Reference, Where

Floats = NDArray[np.float64]

# A number that nobody has seen before may appear a few times by accident.
_SPIKE = 5
# Except for those that programs use instead of nothing.
_NOTHING = {0.0, *(sign * (10.0**n - 1) for sign in (1, -1) for n in range(2, 7)), -1.0, -9.0}


@dataclass(frozen=True)
class Fix:
    """An expression that brings a column back, and the same as text for a script."""

    column: str
    expr: pl.Expr
    code: str

    def only(self, where: Where) -> Fix:
        if where.everything:
            return self
        name = f"pl.col({self.column!r})"
        if where.column:
            values = list(where.values)
            check = f"== {values[0]!r}" if len(values) == 1 else None
            left = f"pl.col({where.column!r}).cast(pl.String)"
            condition = f"{left} {check}" if check else f"{left}.is_in({values!r})"
        else:
            condition = f"pl.int_range(pl.len()) >= {where.from_row}"
        expr = pl.when(where.mask).then(self.expr).otherwise(pl.col(self.column))
        return Fix(self.column, expr, f"pl.when({condition}).then({self.code}).otherwise({name})")

    def apply(self, frame: pl.DataFrame) -> pl.DataFrame:
        return frame.with_columns(self.expr.alias(self.column))


@dataclass(frozen=True)
class Idea:
    name: str
    text: str
    # Turns the new rows back.
    fix: Fix | None = None
    # Does the same to the reference.
    replay: pl.Expr | None = None
    # Nobody would do this on purpose.
    broken: bool = True
    # Everyday reasons are preferred to exotic ones that fit equally well.
    odd: int = 0


@dataclass(frozen=True)
class Cause:
    idea: Idea
    # The distance that is left when the idea is taken into account.
    left: float


def broad(case: Case) -> Iterator[Idea]:
    """Ideas that make sense even if only some of the rows are affected."""
    kind = case.reference.kinds[case.column]
    if kind is Kind.number:
        for factor in _FACTORS:
            yield _scaled(case, factor, _units(factor, case.column, True))
            yield _scaled(case, 1 / factor, _units(factor, case.column, False))
        yield _negated(case)
    elif kind is Kind.category:
        yield from _other_names(case)
    elif kind is Kind.text:
        yield from _texts(case)
    elif kind is Kind.time:
        yield from _times(case)


@dataclass
class Case:
    reference: Reference
    column: str
    # The rows that have moved, and the part of the reference to compare them with.
    rows: pl.DataFrame
    where: Where
    gaps: list[Gap] = field(init=False)
    values: pl.Series = field(init=False)
    usual: pl.Series = field(init=False)

    def __post_init__(self) -> None:
        self.where = self.where if self.where.column else EVERYWHERE
        aspects = self.reference.aspects(self.column)
        self.gaps = self.reference.gaps(aspects, self.rows, self.where)
        self.values = self.rows[self.column]
        self.usual = self.reference.rows(self.where)[self.column]

    @property
    def widest(self) -> Gap:
        return max(self.gaps, key=lambda gap: gap.score)

    @cached_property
    def digits(self) -> int:
        """Digits after the point in the reference, up to 9."""
        values = self.reference.frame.select(decimals_of(pl.col(self.column)).max()).item()
        return 9 if values is None or values > 3 else int(values)

    def exactly(self, value: pl.Expr, code: str) -> tuple[pl.Expr, str]:
        """23.4 should come back as 23.4 and not as 23.400000000000002."""
        return value.round(self.digits), f"({code}).round({self.digits})"

    def col(self) -> str:
        return f"pl.col({self.column!r})"


def explain(case: Case) -> Cause | None:
    """The best idea that brings every aspect of the column back to an ordinary day."""
    kind = case.reference.kinds[case.column]
    ideas: list[Iterator[Idea]] = []
    if kind is Kind.number:
        ideas = [_numbers(case), _written_as(case), _less_exact(case)]
    elif kind is Kind.category:
        ideas = [_other_names(case)]
    elif kind is Kind.text:
        ideas = [_texts(case)]
    elif kind is Kind.time:
        ideas = [_times(case)]
    found = [cause for group in ideas for idea in group if (cause := test(case, idea)) is not None]
    if found:
        return min(found, key=lambda cause: cause.left + 0.02 * cause.idea.odd)
    return _one_value(case)


def test(case: Case, idea: Idea) -> Cause | None:
    reference = case.reference
    left, before = 0.0, max(gap.distance for gap in case.gaps)
    if idea.fix:
        rows = idea.fix.apply(case.rows)
        for gap in reference.gaps(reference.aspects(case.column), rows, case.where):
            if not _close(gap.distance, before, gap) and not _known_again(case, gap):
                return None
            left = max(left, gap.distance)
    elif idea.replay is not None:
        old = reference.rows(case.where).with_columns(idea.replay.alias(case.column))
        for aspect in reference.aspects(case.column):
            if aspect.name == "span":
                continue
            now, then = (
                dict(
                    rows.select(aspect.bucket().alias("b"))["b"].value_counts(name="n").iter_rows()
                )
                for rows in (case.rows, old)
            )
            names = sorted(now.keys() | then.keys())
            one, two = (
                np.array([counts.get(name, 0) for name in names], dtype=np.float64)
                for counts in (now, then)
            )
            distance = float(moved(one, two))
            if not _close(distance, before, reference.gap(aspect, case.rows, case.where)):
                return None
            left = max(left, distance)
    return Cause(idea, left) if left < before / 2 else None


def _close(distance: float, before: float, gap: Gap) -> bool:
    """Like an ordinary day, or like a strange one that was much stranger before."""
    return distance <= gap.typical or distance <= min(gap.limit, before / 4)


def _known_again(case: Case, gap: Gap) -> bool:
    """Impossible values have become possible ones, all of them."""
    before = max((one.unseen for one in case.gaps), default=0.0)
    return before >= 0.01 and gap.unseen == 0 and gap.distance <= gap.limit


# ---- numbers ---------------------------------------------------------------------------------

# Factors that people mix up, with words in the name of a column that tell which units they are.
_FACTORS: dict[float, tuple[tuple[str, str, str], ...]] = {
    10: (),
    100: (
        ("price|cost|total|amount|net|gross|fee|tax|sum|pay|eur|usd", "cents", "whole units"),
        ("share|rate|percent|pct|ratio", "percent", "shares"),
        ("height|width|length|size|depth|_m$", "centimetres", "metres"),
    ),
    1_000: (
        ("weight|mass|kg|gram", "grams", "kilograms"),
        ("time|duration|latency|sec|_s$|_ms$", "milliseconds", "seconds"),
        ("distance|km|length|height|width", "metres", "kilometres"),
    ),
    10_000: (),
    1_000_000: (),
    60: (("hour", "minutes", "hours"), ("time|duration|min|delay|sec", "seconds", "minutes")),
    3_600: (("time|duration|hour", "seconds", "hours"),),
    24: (("day|time|duration|age", "hours", "days"),),
    1_024: (("byte|size|memory|kb|mb", "bytes", "kilobytes"),),
    1.609344: (("", "kilometres", "miles"),),
    2.204623: (("", "pounds", "kilograms"),),
    3.28084: (("", "feet", "metres"),),
    2.54: (("", "centimetres", "inches"),),
}


def _units(factor: float, column: str, larger: bool) -> str:
    for words, small, big in _FACTORS[factor]:
        if re.search(words, column.lower()):
            return f"{small} instead of {big}" if larger else f"{big} instead of {small}"
    return ""


def _filled(values: pl.Series) -> Floats:
    result: Floats = values.drop_nulls().cast(pl.Float64).drop_nans().to_numpy()
    return result


def _scaled(case: Case, factor: float, text: str, odd: int | None = None) -> Idea:
    name, col, code = case.column, pl.col(case.column), case.col()
    shown = number(factor) if factor >= 1 else number(1 / factor)
    if factor >= 1:
        what, back = f"every value is {shown} times larger", col / factor
        how = f"{code} / {factor!r}"
    else:
        what, back = f"every value is {shown} times smaller", col * (1 / factor)
        how = f"{code} * {round(1 / factor, 9)!r}"
    back, how = case.exactly(back, how)
    if odd is None:
        odd = int(abs(math.log10(factor)) % 1 != 0)
    return Idea("scaled", what + (f" ({text})" if text else ""), Fix(name, back, how), odd=odd)


def _negated(case: Case) -> Idea:
    back = Fix(case.column, -pl.col(case.column), f"-{case.col()}")
    return Idea("negated", "the sign is turned around", back)


def _numbers(case: Case) -> Iterator[Idea]:
    new, old = _filled(case.values), _filled(case.usual)
    if not len(new) or not len(old):
        return
    col, code, name = pl.col(case.column), case.col(), case.column
    a, b = np.abs(old[old != 0]), np.abs(new[new != 0])
    if len(a) and len(b):
        ratios = [float(np.quantile(b, q) / np.quantile(a, q)) for q in (0.25, 0.5, 0.75)]
        for factor in _FACTORS:
            if any(0.75 < ratio / factor < 1.33 for ratio in ratios):
                yield _scaled(case, factor, _units(factor, name, True))
            if any(0.75 < ratio * factor < 1.33 for ratio in ratios):
                yield _scaled(case, 1 / factor, _units(factor, name, False))
        middle = ratios[1]
        if max(ratios) < 1.1 * min(ratios) and not 0.95 < middle < 1.05:
            yield _scaled(case, float(f"{middle:.3g}"), "", 3)
    if (new < 0).mean() > 0.5 > (old < 0).mean() or (new > 0).mean() > 0.5 > (old > 0).mean():
        yield _negated(case)
    whole = case.reference.frame[name].dtype.is_integer()
    step = float(np.median(new) - np.median(old))
    step = float(round(step)) if whole else float(f"{step:.3g}")
    if step:
        verb = f"{number(step)} is added to" if step > 0 else f"{number(-step)} is taken from"
        sign = "-" if step > 0 else "+"
        back = Fix(name, *case.exactly(col - step, f"{code} {sign} {abs(step)!r}"))
        yield Idea("shifted", f"{verb} every value", back, odd=3)
    celsius = (np.median(new) - 32) / 1.8
    if (old < 60).all() and abs(celsius - np.median(old)) < old.std():
        back = Fix(name, *case.exactly((col - 32) / 1.8, f"({code} - 32) / 1.8"))
        yield Idea("scaled", "Fahrenheit instead of Celsius", back, odd=1)


def _written_as(case: Case) -> Iterator[Idea]:
    """Empty values that somebody has filled with a number."""
    new, old = _filled(case.values), _filled(case.usual)
    if not len(new) or not case.usual.null_count():
        return
    for value, rows in Counter(new.tolist()).most_common(3):
        before = float((old == value).mean()) if len(old) else 0.0
        if rows / len(new) < 0.01 or before > 0.2 * rows / len(new):
            continue
        yield _filled_with(case, value)


def spike(reference: Reference, column: str, rows: pl.DataFrame) -> tuple[Cause, int] | None:
    """The same impossible number again and again, even if only a few rows have it."""
    new, old = _filled(rows[column]), _filled(reference.frame[column])
    if not len(new) or not len(old):
        return None
    outside = new[(new < old.min()) | (new > old.max())]
    if not len(outside):
        return None
    value, count = Counter(outside.tolist()).most_common(1)[0]
    fewest = 3 if value in _NOTHING else max(_SPIKE, len(rows) / 1000)
    if count < max(fewest, len(outside) / 2):
        return None
    case = Case(reference, column, rows, EVERYWHERE)
    if case.usual.null_count():
        idea = _filled_with(case, value)
        assert idea.fix is not None
        back = [reference.gap(aspect, idea.fix.apply(rows)) for aspect in reference.aspects(column)]
        if not any(gap.wide for gap in back):
            return Cause(idea, max(gap.distance for gap in back)), count
    text = f"{number(value)} appears {count:,} times, never seen before"
    rest = rows.filter(pl.col(column).ne_missing(value))
    left = max(reference.gap(aspect, rest).score for aspect in reference.aspects(column))
    return Cause(Idea("odd-value", text), left), count


def _filled_with(case: Case, value: float) -> Idea:
    same = pl.col(case.column) == value
    code = f"pl.when({case.col()} != {value!r}).then({case.col()})"
    back = Fix(case.column, pl.when(~same).then(pl.col(case.column)), code)
    return Idea("filled", f"empty values are written as {number(value)}", back)


def _less_exact(case: Case) -> Iterator[Idea]:
    col = pl.col(case.column)
    if case.values.dtype.is_float() or case.usual.dtype.is_float():
        for digits, text in ((0, "whole numbers"), (1, "one decimal"), (2, "two decimals")):
            rounded = f"the values are rounded to {text}"
            yield Idea("rounded", rounded, replay=col.round(digits), odd=1)
    new = _filled(case.values)
    if len(new) and (new == new.max()).mean() > 0.01:
        top = float(new.max())
        text = f"nothing is larger than {number(top)}, everything above is cut off"
        yield Idea("clipped", text, replay=col.clip(upper_bound=top))


# ---- names -----------------------------------------------------------------------------------


def _plain(text: str) -> str:
    """What stays of a name without case, accents, spaces and punctuation."""
    letters = unicodedata.normalize("NFKD", text.casefold())
    return "".join(letter for letter in letters if letter.isalnum())


def _other_names(case: Case) -> Iterator[Idea]:
    gap = case.widest
    usual = {name: share for name, share, _ in gap.moves() if share > 0}
    new = {
        name.removeprefix(NEW): share
        for name, _, share in gap.moves()
        if share > 0 and name not in usual and name != NULL
    }
    if not new:
        return
    name, col, code = case.column, pl.col(case.column), case.col()
    if case.values.dtype != pl.String:
        return
    for text, back, how in (
        ("there are spaces around the values", col.str.strip_chars(), "str.strip_chars()"),
        ("the values are in small letters", col.str.to_uppercase(), "str.to_uppercase()"),
        ("the values are in small letters", col.str.to_titlecase(), "str.to_titlecase()"),
        ("the values are in capital letters", col.str.to_lowercase(), "str.to_lowercase()"),
        ("the values are in capital letters", col.str.to_titlecase(), "str.to_titlecase()"),
        ("the values start with a capital letter", col.str.to_lowercase(), "str.to_lowercase()"),
        ("the values are in small letters", col.str.to_titlecase(), "str.to_titlecase()"),
    ):
        yield Idea("rewritten", text, Fix(name, back, f"{code}.{how}"))
    letters = {bad: repair_letters(bad) for bad in new if repair_letters(bad) in usual}
    if letters:
        one, two = next(iter(letters.items()))
        text = f"the letters are broken: {one} is {two}, UTF-8 that was read as Windows-1252"
        yield Idea("encoding", text, _mapped(case, letters))
    known = {_plain(old): old for old in usual}
    same = {label: known[_plain(label)] for label in new if _plain(label) in known}
    if same:
        yield Idea(
            "rewritten",
            f"the values are written differently: {_arrows(same)}",
            _mapped(case, same),
            odd=1,
        )
    gone = {old: share for old, share, now in gap.moves() if now < share / 20 and old != NULL}
    # The most frequent new name for the most frequent old one, as long as the shares agree.
    if same:
        return
    pairs = list(
        zip(sorted(new, key=lambda x: -new[x]), sorted(gone, key=lambda x: -gone[x]), strict=False)
    )
    close = {one: two for one, two in pairs if 0.6 < new[one] / gone[two] < 1.67}
    if close and len(close) == len(new):
        odd = 1 + len(close)
        yield Idea(
            "renamed", f"values have a new name: {_arrows(close)}", _mapped(case, close), odd=odd
        )
    yield from _also(case, gap, new)


def _also(case: Case, gap: Gap, new: dict[str, float]) -> Iterator[Idea]:
    """A new name that only some of the rows use."""
    fewer = [(old, was - now) for old, was, now in gap.moves() if was > now and old != NULL]
    for label, share in sorted(new.items(), key=lambda item: -item[1])[:2]:
        for old, lost in fewer[:3]:
            if 0.5 < lost / share < 2 and len(new) == 1:
                text = f"{old} is also called {label} now"
                yield Idea("renamed", text, _mapped(case, {label: old}), odd=3)


def _arrows(names: dict[str, str]) -> str:
    shown = [f"{old} is now {new}" for new, old in list(names.items())[:3]]
    more = len(names) - len(shown)
    return ", ".join(shown) + (f" and {more} more" if more > 0 else "")


def _mapped(case: Case, names: dict[str, str]) -> Fix:
    return Fix(case.column, pl.col(case.column).replace(names), f"{case.col()}.replace({names!r})")


def _texts(case: Case) -> Iterator[Idea]:
    name, col, code = case.column, pl.col(case.column), case.col()
    new, old = case.values.drop_nulls(), case.usual.drop_nulls()
    if new.is_empty() or old.is_empty():
        return
    simple = (
        ("there are spaces around the values", col.str.strip_chars(), "str.strip_chars()"),
        ("the values are in quotes", col.str.strip_chars("'\""), "str.strip_chars('\\'\"')"),
        ("the values are in small letters", col.str.to_uppercase(), "str.to_uppercase()"),
        ("the values are in small letters", col.str.to_titlecase(), "str.to_titlecase()"),
        ("the values are in capital letters", col.str.to_lowercase(), "str.to_lowercase()"),
        ("the values are in capital letters", col.str.to_titlecase(), "str.to_titlecase()"),
    )
    for text, expr, how in simple:
        yield Idea("rewritten", text, Fix(name, expr, f"{code}.{how}"))
    lengths = old.str.len_chars()
    size = lengths.max()
    if isinstance(size, int) and lengths.min() == size and old.str.starts_with("0").any():
        back = Fix(name, col.str.zfill(size), f"{code}.str.zfill({size})")
        yield Idea("rewritten", "the zeros at the start are gone, as after a visit to Excel", back)
    for sign, series in (("added", new), ("gone", old)):
        start = _common_start(series)
        other = old if sign == "added" else new
        start = start.removesuffix(_common_start(other))
        if not start or other.str.starts_with(start).mean() > 0.05:  # type: ignore[operator]
            continue
        if sign == "added":
            back = Fix(name, col.str.strip_prefix(start), f"{code}.str.strip_prefix({start!r})")
            yield Idea("rewritten", f"the values start with {start} now", back, odd=1)
        else:
            back = Fix(name, pl.lit(start) + col, f"pl.lit({start!r}) + {code}")
            yield Idea("rewritten", f"{start} at the start is gone", back, odd=1)
    if repair_letters("".join(new.head(200))) != "".join(new.head(200)):
        back = Fix(
            name,
            col.map_elements(repair_letters, return_dtype=pl.String),
            f"{code}.map_elements(driftgate.repair_letters, return_dtype=pl.String)",
        )
        text = "the letters are broken, UTF-8 that was read as Windows-1252"
        yield Idea("encoding", text, back)
    longest = new.str.len_chars().max()
    if isinstance(longest, int) and isinstance(size, int) and longest < size:
        text = f"the values are cut after {longest} characters"
        yield Idea("clipped", text, replay=col.str.slice(0, longest))


def _common_start(values: pl.Series) -> str:
    first, last = values.min(), values.max()
    if not isinstance(first, str) or not isinstance(last, str):
        return ""
    size = 0
    while size < min(len(first), len(last)) and first[size] == last[size]:
        size += 1
    return first[:size].rstrip("0123456789") if size < len(first) else ""


# ---- times -----------------------------------------------------------------------------------


def _times(case: Case) -> Iterator[Idea]:
    name, col, code = case.column, pl.col(case.column), case.col()
    has_time = isinstance(case.values.dtype, pl.Datetime)
    if has_time:
        for half in range(-28, 29):
            minutes = half * 30
            if not minutes:
                continue
            size = number(abs(minutes) / 60)
            hours = "hour" if size == "1" else "hours"
            text = f"every time is {size} {hours} {'later' if minutes > 0 else 'earlier'}"
            back = Fix(
                name,
                col - pl.duration(minutes=minutes),
                f"{code} - pl.duration(minutes={minutes})",
            )
            yield Idea("shifted", f"{text} (another time zone, or summer time)", back, odd=half % 2)
        text = "the time of day is gone, only the date is left"
        yield Idea("rounded", text, replay=col.dt.truncate("1d"))
    layout, reader = "%Y-%d-%m", "to_date"
    if has_time:
        layout, reader = "%Y-%d-%m %H:%M:%S%.f", "to_datetime"
    written = layout.replace("%d-%m", "%m-%d")
    turned = col.dt.to_string(written).str
    swap = (turned.to_datetime if has_time else turned.to_date)(layout, strict=False)
    how = f"{code}.dt.to_string({written!r}).str.{reader}({layout!r}, strict=False)"
    back = Fix(name, pl.coalesce(swap.cast(case.values.dtype), col), f"pl.coalesce({how}, {code})")
    yield Idea("rewritten", "day and month are swapped", back)


# ---- one bucket ------------------------------------------------------------------------------


def _one_value(case: Case) -> Cause | None:
    """One value has more or fewer rows, and nothing else has happened."""
    gap = case.widest
    for bucket, usual, now in gap.moves()[:2]:
        i = gap.buckets.index(bucket)
        left = float(moved(np.delete(gap.now, i), np.delete(gap.usual, i)))
        if left > gap.typical or left > gap.distance / 2 or now > 0.98:
            continue
        label = bucket.removeprefix(NEW)
        before = "never seen before" if usual == 0 else f"usually {usual:.1%}"
        if bucket == NULL:
            text = f"{now:.1%} of the values are empty, {before}"
        elif now == 0:
            text = f"no rows with {label}, {before}"
        elif gap.aspect.name == "decimals":
            text = f"{now:.1%} of the values have {label} decimals, {before}"
        elif gap.aspect.name == "shape":
            text = f"{now:.1%} of the values look like {label}, {before}"
        elif gap.aspect.name == "values":
            text = f"{now:.1%} of the rows have {label}, {before}"
        else:
            continue
        broken = bucket == NULL or 0 in (usual, now)
        return Cause(Idea("one-value", f"{text}, and the rest is as always", broken=broken), left)
    return None
