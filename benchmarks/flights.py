"""How often driftgate is wrong, measured on 336,776 real flights from New York in 2013.

Every checked day is compared with the 28 days before it. First as it is: an alarm on such a
day is false, unless something did happen. Then with one accident planted by chance: it should
be found, explained, and turned back so that the repaired day equals the real one.

    uv run --group bench python benchmarks/flights.py [--days 60] [--accidents 200] [--seed 1]
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import random
import zipfile
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from driftgate.check import Result, check
from driftgate.contract import Contract
from driftgate.files import typed
from driftgate.learn import from_frame
from driftgate.noise import shares
from driftgate.reference import BATCH, Reference

WINDOW = 28
_LEFT_OUT = ["year", "month", "day", "flight"]


def flights() -> pl.DataFrame:
    """The CSV file inside of the PyPI package nycflights13 (public domain)."""
    spec = importlib.util.find_spec("nycflights13")
    if spec is None or spec.origin is None:
        raise SystemExit("uv sync --group bench")
    with zipfile.ZipFile(Path(spec.origin).parent / "data/flights.csv.zip") as archive:
        text = archive.read(archive.namelist()[0])
    frame = typed(pl.read_csv(io.BytesIO(text), infer_schema=False))
    day = pl.date("year", "month", "day").cast(pl.String).alias(BATCH)
    return frame.with_columns(day).drop(_LEFT_OUT)


@dataclass(frozen=True)
class Accident:
    rule: str
    columns: list[str]
    change: Callable[[str], pl.Expr]
    # Whether the repaired column has to be equal to the original.
    exact: bool = True


NUMBERS = ["air_time", "distance", "sched_dep_time", "dep_time"]
ACCIDENTS = {
    "100 times larger": Accident("scaled", NUMBERS, lambda name: pl.col(name) * 100),
    "seconds instead of minutes": Accident("scaled", ["air_time"], lambda name: pl.col(name) * 60),
    "kilometres instead of miles": Accident(
        "scaled",
        ["distance"],
        lambda name: (pl.col(name) * 1.609344).round(0).cast(pl.Int64),
        False,
    ),
    "empty values as 0": Accident(
        "filled", ["dep_time", "arr_time", "air_time"], lambda name: pl.col(name).fill_null(0)
    ),
    "empty values as -999": Accident(
        "filled", ["dep_delay", "arr_delay"], lambda name: pl.col(name).fill_null(-999)
    ),
    "another time zone": Accident(
        "shifted", ["time_hour"], lambda name: pl.col(name) + pl.duration(hours=5)
    ),
    "small letters": Accident(
        "rewritten", ["carrier", "origin", "dest"], lambda name: pl.col(name).str.to_lowercase()
    ),
    "spaces at the end": Accident(
        "rewritten", ["carrier", "origin"], lambda name: pl.col(name) + " "
    ),
    "a new name for one value": Accident(
        "renamed", ["origin"], lambda name: pl.col(name).replace({"JFK": "Kennedy"})
    ),
}


def window(frame: pl.DataFrame, days: list[str], i: int) -> tuple[Contract, Reference]:
    past = frame.filter(pl.col(BATCH).is_in(days[i - WINDOW : i]))
    learned = from_frame(past, "flights", 100_000)
    return learned.contract, learned.reference


def usual_alarms(rows: pl.DataFrame, reference: Reference) -> tuple[bool, bool]:
    """What the two most popular recipes say: PSI above 0.2, Kolmogorov-Smirnov below 0.05."""
    psi = ks = False
    for name in rows.columns:
        aspect = reference.aspects(name)[0]
        gap = reference.gap(aspect, rows)
        now, then = shares(gap.now).clip(1e-4), shares(gap.usual).clip(1e-4)
        psi |= bool(((now - then) * np.log(now / then)).sum() > 0.2)
        if rows.schema[name].is_numeric():
            one = np.sort(rows[name].drop_nulls().to_numpy())
            two = np.sort(reference.frame[name].drop_nulls().to_numpy())
            both = np.concatenate([one, two])
            gaps = np.searchsorted(one, both, "right") / len(one)
            distance = np.abs(gaps - np.searchsorted(two, both, "right") / len(two)).max()
            size = np.sqrt(len(one) * len(two) / (len(one) + len(two)))
            ks |= bool(distance * size > 1.358)
    return psi, ks


def describe(result: Result) -> str:
    return "; ".join(f"{item.text} {item.where}".strip() for item in result.incidents)


def quiet_days(frame: pl.DataFrame, days: list[str], count: int, rng: random.Random) -> None:
    chosen = sorted(rng.sample(range(WINDOW, len(days)), count))
    alarms, psi, ks = [], 0, 0
    for i in chosen:
        contract, reference = window(frame, days, i)
        rows = frame.filter(pl.col(BATCH) == pl.lit(days[i])).drop(BATCH)
        result = check(days[i], rows, contract, reference)
        one, two = usual_alarms(rows, reference)
        psi, ks = psi + one, ks + two
        if result.incidents:
            alarms.append((days[i], describe(result)))
    print(f"{count} real days as they are")
    print(f"  driftgate      {len(alarms)} alarms")
    print(f"  PSI > 0.2      {psi} alarms")
    print(f"  KS p < 0.05    {ks} alarms")
    for day, text in alarms:
        print(f"  {day}  {text[:160]}")


def accidents(frame: pl.DataFrame, days: list[str], count: int, rng: random.Random) -> None:
    table: dict[str, Counter[str]] = defaultdict(Counter)
    for n in range(count):
        name = list(ACCIDENTS)[n % len(ACCIDENTS)]
        accident = ACCIDENTS[name]
        i = rng.randrange(WINDOW, len(days))
        column = rng.choice(accident.columns)
        contract, reference = window(frame, days, i)
        rows = frame.filter(pl.col(BATCH) == pl.lit(days[i])).drop(BATCH)
        part, mask = "everywhere", pl.lit(True)
        if n // len(ACCIDENTS) % 3 == 1 and column != "carrier":
            carrier = rng.choice(["UA", "B6", "EV", "DL"])
            part, mask = f"where carrier is {carrier}", pl.col("carrier") == carrier
        elif n // len(ACCIDENTS) % 3 == 2:
            start = rng.randrange(len(rows) // 5, len(rows) * 4 // 5)
            part, mask = "from row", pl.int_range(pl.len()) >= start
        broken = rows.with_columns(
            pl.when(mask).then(accident.change(column)).otherwise(pl.col(column)).alias(column)
        )
        same = broken.equals(rows)
        if same:
            continue
        result = check(days[i], broken, contract, reference)
        own = [item for item in result.incidents if column in item.columns]
        counts = table[name]
        counts["n"] += 1
        counts["found"] += bool(own)
        right = [item for item in own if item.rule == accident.rule]
        counts["explained"] += bool(right)
        fixed = result.repaired[column]
        counts["restored"] += fixed.equals(rows[column]) or (
            not accident.exact and bool(((fixed - rows[column]).abs().max() or 0) <= 1)  # type: ignore[operator]
        )
        if not right:
            print(f"  missed: {name} in {column} {part} on {days[i]}: {describe(result)[:200]}")
    total: Counter[str] = Counter()
    print(f"{'accident':30}{'n':>5}{'found':>8}{'explained':>11}{'restored':>10}")
    for name, counts in table.items():
        total += counts
        print(_line(name, counts))
    print(_line("all", total))


def _line(name: str, counts: Counter[str]) -> str:
    found, explained, restored = (counts[key] for key in ("found", "explained", "restored"))
    return f"{name:30}{counts['n']:>5}{found:>8}{explained:>11}{restored:>10}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=60)
    parser.add_argument("--accidents", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1)
    options = parser.parse_args()
    frame = flights()
    days = sorted(frame[BATCH].unique())
    rng = random.Random(options.seed)
    if options.days:
        quiet_days(frame, days, options.days, rng)
    if options.accidents:
        accidents(frame, days, options.accidents, rng)


if __name__ == "__main__":
    main()
