"""Compares a file with its contract and turns what it finds into a few sentences.

One accident breaks many rules at once. So causes are looked for first, every proven cause is
turned back, and only what is still broken after that is reported on its own.
"""

from __future__ import annotations

import keyword
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from enum import StrEnum

import numpy as np
import polars as pl

from driftgate import causes, rules
from driftgate.buckets import Aspect, Kind
from driftgate.causes import Case, Cause, Fix
from driftgate.contract import Contract
from driftgate.files import typed
from driftgate.fit import fit
from driftgate.learn import fingerprint
from driftgate.noise import Counts, moved, shares
from driftgate.reference import EVERYWHERE, Gap, Reference, Where
from driftgate.where import first_row, of_idea, places

# A batch with fewer rows is checked by the rules only.
FEWEST = 30
# So many rows are enough to find out what happened to a larger file.
_ENOUGH = 40_000


class Severity(StrEnum):
    error = "error"
    warning = "warning"


@dataclass(frozen=True)
class Picture:
    """The shares of the buckets: usually, now, and when the cause is turned back."""

    title: str
    buckets: tuple[str, ...]
    usual: tuple[float, ...]
    now: tuple[float, ...]
    fixed: tuple[float, ...] | None = None
    # From small to large, and not a list of names.
    numeric: bool = False


@dataclass
class Incident:
    rule: str
    severity: Severity
    columns: tuple[str, ...]
    text: str
    where: str = ""
    rows: int = 0
    share: float = 0.0
    # The share of rows that have moved, what is normal, and what is left after the fix.
    moved: float | None = None
    limit: float | None = None
    left: float | None = None
    code: str = ""
    # The cause is known, but nothing can bring the values back.
    lost: bool = False
    examples: tuple[str, ...] = ()
    # Broken rules and moved columns that are gone when this is repaired.
    explains: list[str] = field(default_factory=list)
    picture: Picture | None = None


@dataclass
class Result:
    name: str
    rows: int
    incidents: list[Incident]
    # Distance and limit for every aspect, for the overview.
    scores: dict[str, tuple[float, float]]
    repaired: pl.DataFrame
    # The repair as Polars code, in the order in which it has to be done.
    steps: tuple[str, ...] = ()
    fingerprint: str = ""

    @property
    def severity(self) -> Severity | None:
        if not self.incidents:
            return None
        errors = any(item.severity is Severity.error for item in self.incidents)
        return Severity.error if errors else Severity.warning


def split(frame: pl.DataFrame, name: str, contract: Contract) -> list[tuple[str, pl.DataFrame]]:
    """A file with many days is checked day by day."""
    batches = contract.batches
    if not batches or batches.column not in frame.columns:
        return [(name, frame)]
    try:
        keys = typed(frame.select(batches.column)).select(batches.key().alias("k")).to_series()
    except pl.exceptions.PolarsError:
        return [(name, frame)]
    if keys.n_unique() < 2 or keys.null_count() > len(keys) / 2:
        return [(name, frame)]
    names = sorted(keys.drop_nulls().unique())
    parts = [(key, frame.filter((keys == pl.Series([key])).fill_null(False))) for key in names]
    lost = frame.filter(keys.is_null())
    return parts if lost.is_empty() else [*parts, (f"without {batches.column}", lost)]


def check(name: str, frame: pl.DataFrame, contract: Contract, reference: Reference) -> Result:
    rows, changes = fit(frame, contract, reference)
    incidents = [
        Incident(
            change.rule,
            Severity.error if change.error else Severity.warning,
            (change.column,),
            change.text,
            rows=change.rows,
            share=change.share,
            examples=change.examples,
            code=_line(change.fix) if change.fix else _renaming(change.renamed),
        )
        for change in changes
    ]
    broken = rules.check(rows, contract)
    print_ = fingerprint(rows) if len(rows) else ""
    twin = reference.prints_of(print_)
    if twin and twin != name:
        text = f"exactly the same rows as {twin}"
        incidents.append(
            Incident("same-again", Severity.error, (), text, rows=len(rows), share=1.0)
        )
    gaps = _measure(rows, contract, reference) if len(rows) >= FEWEST else {}
    scores = {gap.aspect.title: (gap.distance, gap.limit) for gap in gaps.values()}
    rows, repeated = _repeated(rows, broken)
    if repeated:
        incidents.append(repeated)
    if gaps:
        rows, found = _investigate(rows, reference, gaps)
        incidents += found
    rows = _whole_again(rows, contract, incidents)
    still = {item.key: item for item in rules.check(rows, contract)}
    for item in broken:
        cause = _responsible(item, incidents)
        if cause and (item.key not in still or cause.lost):
            cause.explains.append(item.text)
        else:
            incidents.append(_rule_incident(still.get(item.key, item)))
    steps = tuple(item.code for item in incidents if item.code)
    incidents.sort(
        key=lambda item: (item.severity is not Severity.error, -(item.moved or item.share))
    )
    return Result(name, len(frame), incidents, scores, rows, steps, print_)


def _whole_again(rows: pl.DataFrame, contract: Contract, incidents: list[Incident]) -> pl.DataFrame:
    """Whole numbers that were divided by something are whole numbers after the repair."""
    for name, rule in contract.columns.items():
        if rule.type != "integer" or name not in rows.columns or not rows.schema[name].is_float():
            continue
        values = rows[name]
        cause = next((item for item in incidents if name in item.columns and item.code), None)
        if cause is None or (values != values.round()).any():
            continue
        rows = rows.with_columns(values.cast(pl.Int64))
        cause.code += f".with_columns(pl.col({name!r}).cast(pl.Int64))"
        for item in [one for one in incidents if one.rule == "type" and one.columns == (name,)]:
            if not item.code:
                incidents.remove(item)
                cause.explains.append(item.text)
    return rows


def _line(fix: Fix) -> str:
    simple = fix.column.isidentifier() and not keyword.iskeyword(fix.column)
    column = f"{fix.column}={fix.code}" if simple else f"({fix.code}).alias({fix.column!r})"
    return f"rows.with_columns({column})"


def _renaming(names: tuple[str, str] | None) -> str:
    return f"rows.rename({{{names[0]!r}: {names[1]!r}}})" if names else ""


def _rule_incident(item: rules.Broken) -> Incident:
    # A few odd rows can wait, a lot of them cannot.
    severity = Severity.error if item.share >= 0.005 or item.rule == "rows" else Severity.warning
    return Incident(
        item.rule,
        severity,
        item.columns,
        item.text,
        rows=item.rows,
        share=item.share,
        examples=item.examples,
    )


def _responsible(item: rules.Broken, incidents: list[Incident]) -> Incident | None:
    """The incident that has broken a rule."""
    for incident in incidents:
        if set(incident.columns) & set(item.columns) or incident.rule == "repeated-rows":
            return incident
    return None


def _repeated(
    rows: pl.DataFrame, broken: list[rules.Broken]
) -> tuple[pl.DataFrame, Incident | None]:
    """Whole rows that are there twice. Only where every row should be different."""
    if not any(item.rule == "unique" for item in broken):
        return rows, None
    once = rows.unique(maintain_order=True)
    extra = len(rows) - len(once)
    if not extra:
        return rows, None
    text = f"{extra:,} rows are there more than once"
    incident = Incident(
        "repeated-rows", Severity.error, (), text, rows=extra, share=extra / len(rows)
    )
    incident.code = "rows.unique(maintain_order=True)"
    return once, incident


def _measure(
    rows: pl.DataFrame, contract: Contract, reference: Reference
) -> dict[tuple[str, str], Gap]:
    aspects = [
        aspect
        for name, rule in contract.columns.items()
        if name in rows.columns and name in reference.kinds and rule.drift != "off"
        for aspect in reference.aspects(name)
    ]
    gaps = {}
    for gap in reference.gaps(aspects, rows):
        name = gap.aspect.column
        drift = contract.columns[name].drift
        gaps[name, gap.aspect.name] = gap if drift is None else replace(gap, limit=float(drift))
    return gaps


def _investigate(
    rows: pl.DataFrame,
    reference: Reference,
    gaps: dict[tuple[str, str], Gap],
) -> tuple[pl.DataFrame, list[Incident]]:
    rows, incidents = _spikes(rows, reference, gaps)
    wide = _wide(gaps)
    for one, two in _swapped(rows, reference, wide):
        text = f"{one} and {two} have changed places"
        gap = wide[one][0]
        rows = rows.rename({one: two, two: one}).select(rows.columns)
        picture = _picture(reference, gap, rows)
        found = Incident("swapped", Severity.error, (one, two), text, moved=gap.distance)
        found.limit, found.picture = gap.limit, picture
        found.left = reference.gap(gap.aspect, rows).distance
        found.code = f"rows.rename({{{one!r}: {two!r}, {two!r}: {one!r}}}).select(rows.columns)"
        incidents.append(found)
        del wide[one], wide[two]
    unexplained: list[Gap] = []
    for column in sorted(wide, key=lambda name: -max(gap.score for gap in wide[name])):
        cause, where, part = _explain(rows, reference, column, wide[column])
        gap = max(wide[column], key=lambda item: item.score)
        if cause is None:
            # A few impossible values are reported by the rules.
            if gap.wide:
                unexplained.append(gap)
            continue
        size = len(part)
        found = Incident(
            cause.idea.name,
            Severity.error if cause.idea.broken else Severity.warning,
            (column,),
            f"{column}: {cause.idea.text}",
            where=where.text,
            rows=size,
            share=size / len(rows),
            moved=gap.distance,
            limit=gap.limit,
            left=cause.left,
            lost=cause.idea.replay is not None,
        )
        if cause.idea.fix:
            fix = cause.idea.fix.only(where)
            before, rows = rows[column], fix.apply(rows)
            found.code = _line(fix)
            found.rows, found.examples = _changes(before, rows[column])
            found.share = found.rows / len(rows)
            found.left = reference.gap(gap.aspect, rows).distance
        # The values themselves say more than their length or their digits.
        shown = next((one for one in wide[column] if one.aspect.name == "values"), gap)
        found.picture = _picture(reference, shown, rows if cause.idea.fix else None)
        incidents.append(found)
    incidents += _mixtures(rows, reference, unexplained, incidents)
    return rows, incidents


def _changes(before: pl.Series, after: pl.Series) -> tuple[int, tuple[str, ...]]:
    """How many values a fix has changed, and two of them to look at."""
    both = pl.DataFrame({"before": before, "after": after}).with_row_index("n", offset=1)
    changed = both.filter(
        pl.col("before").cast(pl.String).ne_missing(pl.col("after").cast(pl.String))
    )
    different = changed.unique("before", keep="first", maintain_order=True).head(2)
    examples = tuple(
        f"row {n:,}: {_shown(old)} -> {_shown(new)}" for n, old, new in different.iter_rows()
    )
    return len(changed), examples


def _shown(value: object) -> str:
    if value is None:
        return "nothing"
    if isinstance(value, float):
        return f"{value:.12g}"
    # Spaces and quotes matter in texts.
    return repr(value)[:60] if isinstance(value, str) else str(value)


def _spikes(
    rows: pl.DataFrame, reference: Reference, gaps: dict[tuple[str, str], Gap]
) -> tuple[pl.DataFrame, list[Incident]]:
    incidents = []
    for (column, name), gap in list(gaps.items()):
        if name != "values" or reference.kinds[column] is not Kind.number:
            continue
        found = causes.spike(reference, column, rows)
        if not found:
            continue
        cause, count = found
        incident = Incident(
            cause.idea.name,
            Severity.error,
            (column,),
            f"{column}: {cause.idea.text}",
            rows=count,
            share=count / len(rows),
            moved=gap.distance,
            limit=gap.limit,
            left=cause.left,
        )
        if cause.idea.fix:
            rows = cause.idea.fix.apply(rows)
            incident.code = _line(cause.idea.fix)
            incident.picture = _picture(reference, gap, rows)
            for aspect in reference.aspects(column):
                gaps[column, aspect.name] = reference.gap(aspect, rows)
            incidents.append(incident)
        elif cause.left <= 1:
            # All the other rows are as always, so this is the whole story.
            incident.lost = True
            for aspect in reference.aspects(column):
                gaps.pop((column, aspect.name), None)
            incidents.append(incident)
    return rows, incidents


def _wide(gaps: dict[tuple[str, str], Gap]) -> dict[str, list[Gap]]:
    found: dict[str, list[Gap]] = {}
    for (name, _), gap in gaps.items():
        if gap.strange:
            found.setdefault(name, []).append(gap)
    return found


def _swapped(
    rows: pl.DataFrame, reference: Reference, wide: dict[str, list[Gap]]
) -> list[tuple[str, str]]:
    pairs = []
    names = [name for name in wide if reference.kinds[name] is not Kind.other]
    taken: set[str] = set()
    for i, one in enumerate(names):
        for two in names[i + 1 :]:
            if one in taken or two in taken or rows.schema[one] != rows.schema[two]:
                continue
            back = rows.select(pl.col(two).alias(one), pl.col(one).alias(two))
            gaps = [
                reference.gap(aspect, back) for n in (one, two) for aspect in reference.aspects(n)
            ]
            if all(gap.distance <= gap.typical for gap in gaps):
                pairs.append((one, two))
                taken |= {one, two}
    return pairs


def _explain(
    rows: pl.DataFrame, reference: Reference, column: str, gaps: list[Gap]
) -> tuple[Cause | None, Where, pl.DataFrame]:
    """What happened, and where. In a large file some of the rows can tell that as well."""
    if len(rows) <= 2 * _ENOUGH or reference.kinds[column] is Kind.category:
        return _explain_all(rows, reference, column, gaps)
    index = pl.Series(np.sort(np.random.default_rng(0).choice(len(rows), _ENOUGH, replace=False)))
    few = rows[index]
    again = reference.gaps([gap.aspect for gap in gaps], few)
    cause, where, _ = _explain_all(few, reference, column, again)
    if cause is None:
        return None, where, rows
    if where.from_row:
        where = Where(from_row=index[where.from_row])
        if cause.idea.fix:
            back = cause.idea.fix.apply(rows)
            start = first_row(reference, column, rows, back, where.from_row or 0)
            where = Where(from_row=start)
    part = rows if where.everything else rows.filter(where.mask.fill_null(False))
    if reference.kinds[column] is not Kind.time:
        # Names, lengths and medians are only certain if all rows are looked at.
        cause = causes.explain(Case(reference, column, part, where)) or cause
    return cause, where, part


def _explain_all(
    rows: pl.DataFrame, reference: Reference, column: str, gaps: list[Gap]
) -> tuple[Cause | None, Where, pl.DataFrame]:
    widest = max(gaps, key=lambda gap: gap.score)
    weak: tuple[Cause, Where, pl.DataFrame] | None = None
    for where in places(reference, widest.aspect, rows):
        part = rows if where.everything else rows.filter(where.mask.fill_null(False))
        case = Case(reference, column, part, where)
        cause = causes.explain(case)
        if not cause:
            continue
        if cause.idea.name != "one-value":
            if where.from_row and cause.idea.fix:
                back = cause.idea.fix.apply(rows)
                start = first_row(reference, column, rows, back, where.from_row)
                where = Where(from_row=start)
                part = rows[start:]
            return cause, where, part
        weak = weak or (cause, where, part)
    return _explain_some(rows, reference, column) or weak or (None, EVERYWHERE, rows)


def _explain_some(
    rows: pl.DataFrame, reference: Reference, column: str
) -> tuple[Cause, Where, pl.DataFrame] | None:
    """Starts from the ideas: which rows would each of them make better?"""
    case = Case(reference, column, rows, EVERYWHERE)
    found: list[tuple[float, int, Cause, Where]] = []
    for idea in causes.broad(case):
        if not idea.fix:
            continue
        for where in of_idea(reference, column, rows, idea.fix.apply(rows)):
            cause = causes.test(case, replace(idea, fix=idea.fix.only(where)))
            if cause:
                found.append(
                    (cause.left + 0.02 * idea.odd, len(found), Cause(idea, cause.left), where)
                )
    if not found:
        return None
    _, _, cause, where = min(found, key=lambda item: item[:2])
    return cause, where, rows.filter(where.mask.fill_null(False))


def _picture(reference: Reference, gap: Gap, fixed: pl.DataFrame | None) -> Picture:
    names = _in_order(gap)
    place = {name: i for i, name in enumerate(gap.buckets)}

    def of(counts: Counts) -> tuple[float, ...]:
        found = shares(counts)
        return tuple(
            round(float(found[place[name]]), 4) if name in place else 0.0 for name in names
        )

    after = None
    if fixed is not None:
        again = reference.gap(gap.aspect, fixed)
        found = dict(zip(again.buckets, shares(again.now), strict=True))
        after = tuple(round(float(found.get(name, 0.0)), 4) for name in names)
    return Picture(
        gap.aspect.title, tuple(names), of(gap.usual), of(gap.now), after, gap.aspect.numeric
    )


def _in_order(gap: Gap) -> list[str]:
    """Numbers from small to large, names from frequent to rare."""
    known = [name for name in gap.aspect.labels if name in gap.buckets]
    rest = [name for name in gap.buckets if name not in set(known)]
    if gap.aspect.numeric:
        known.sort(key=gap.aspect.place)
    return [*known, *rest]


def _mixtures(
    rows: pl.DataFrame, reference: Reference, gaps: list[Gap], incidents: list[Incident]
) -> Iterator[Incident]:
    """Some columns only follow another one: more parcels to France, longer ways."""
    groups = reference.categories()
    known = {
        item.columns[0]: item for item in incidents if item.columns and item.columns[0] in groups
    }
    leaders = [gap.aspect.column for gap in gaps if gap.aspect.column in groups]
    followers: dict[str, list[Gap]] = {}
    followed: set[str] = set()
    for gap in sorted(gaps, key=lambda item: -item.score):
        own = gap.aspect.column
        for name in [*known, *leaders]:
            # Out of a shop and its city, the shop is the one that leads.
            fewer = reference.different(name) < reference.different(own)
            if name in {own, *followed} or not (fewer or own not in groups):
                continue
            if _follows(rows, reference, gap.aspect, name):
                followers.setdefault(name, []).append(gap)
                followed.add(own)
                break
    for name, item in known.items():
        for gap in followers.get(name, []):
            item.explains.append(
                f"{gap.aspect.title} moves with it ({gap.distance:.0%} of the rows)"
            )
    done = [gap for group in followers.values() for gap in group]
    for gap in gaps:
        if gap in done:
            continue
        found = Incident(
            "drift",
            Severity.warning,
            (gap.aspect.column,),
            f"{gap.aspect.title}: {_moves(gap)}",
            rows=round(gap.distance * len(rows)),
            share=gap.distance,
            moved=gap.distance,
            limit=gap.limit,
            picture=_picture(reference, gap, None),
        )
        for other in followers.get(gap.aspect.column, []):
            found.explains.append(
                f"{other.aspect.title} moves with it ({other.distance:.0%} of the rows)"
            )
        place = next(places(reference, gap.aspect, rows))
        found.where = place.text
        yield found


def _follows(rows: pl.DataFrame, reference: Reference, aspect: Aspect, leader: str) -> bool:
    """Whether a column is as always inside of every group of another one."""
    text = pl.col(leader).cast(pl.String).alias("v")
    new = rows.select(text, aspect.bucket().alias("b"))
    old = reference.frame.select(text).with_columns(reference.labelled(aspect).alias("b"))
    sizes = dict(old.group_by("v").len().iter_rows())
    counts = dict(new.group_by("v").len().iter_rows())
    # Every group gets the weight that it usually has.
    weights = {name: sizes.get(name, 0) / size for name, size in counts.items()}
    table = new.group_by("v", "b").len()
    buckets = sorted({*table["b"], *old["b"]})
    place = {name: i for i, name in enumerate(buckets)}
    now, usual = np.zeros(len(buckets)), np.zeros(len(buckets))
    for value, bucket, size in table.iter_rows():
        now[place[bucket]] += size * weights[value]
    for value, bucket, size in old.group_by("v", "b").len().iter_rows():
        if value in counts:
            usual[place[bucket]] += size
    gap = reference.gap(aspect, rows)
    return float(moved(now, usual)) <= min(gap.typical, gap.distance / 2)


def _moves(gap: Gap) -> str:
    """The buckets that have changed most, in words."""
    parts = []
    for name, usual, now in gap.moves()[:2]:
        parts.append(f"{name} {now:.0%} instead of {usual:.0%}")
    return f"{gap.distance:.0%} of the rows have moved, " + ", ".join(parts)
