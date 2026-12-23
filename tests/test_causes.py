from __future__ import annotations

from collections.abc import Callable

import polars as pl
import pytest

from driftgate import demo
from driftgate.check import Severity
from driftgate.learn import Learned
from driftgate.letters import repair_letters
from tests.helpers import learned_machines, look, machines, redo, same


@pytest.fixture(scope="module")
def shop() -> Learned:
    return demo.learned(100_000)


@pytest.fixture(scope="module")
def plant() -> Learned:
    return learned_machines()


@pytest.mark.parametrize("day", [31, 47])
@pytest.mark.parametrize("accident", demo.ACCIDENTS, ids=lambda one: one.rule + "-" + one.column)
def test_accidents_of_the_shop(shop: Learned, accident: demo.Accident, day: int) -> None:
    original = demo.day(day)
    broken = accident.do(original)
    result = look(shop, broken)
    first = result.incidents[0]
    assert first.rule == accident.rule
    assert accident.column in (*first.columns, "")
    assert accident.where in first.where
    assert result.severity is Severity.error
    if first.code:
        assert same(result.repaired.select(original.columns), original)
        assert same(redo(broken, result), result.repaired)
    else:
        assert accident.rule in {"one-value", "rounded"}


T, B, N, S = (pl.col(name) for name in ("temperature", "balance", "parts", "serial"))
K, W, D, P = (pl.col(name) for name in ("kind", "seen", "due", "operator"))
MACHINES: dict[str, tuple[pl.Expr, str, str, str]] = {
    "fahrenheit": ((T * 1.8 + 32).alias("temperature"), "scaled", "Fahrenheit", ""),
    "negated": ((-B).alias("balance"), "negated", "sign", ""),
    "negated for one kind": (
        pl.when(K == "Lathe").then(-B).otherwise(B).alias("balance"),
        "negated",
        "sign",
        "where kind is Lathe",
    ),
    "thousand times smaller": (
        (N.cast(pl.Float64) / 1000).alias("parts"),
        "scaled",
        "1000 times smaller",
        "",
    ),
    "missing numbers as -999": (
        pl.when(pl.int_range(pl.len()) % 9 == 0).then(-999.0).otherwise(T).alias("temperature"),
        "odd-value",
        "-999 appears",
        "",
    ),
    "a prefix is gone": (
        S.str.slice(2).alias("serial"),
        "rewritten",
        "SN at the start is gone",
        "",
    ),
    "a prefix is new": ((pl.lit("DE-") + S).alias("serial"), "rewritten", "start with DE-", ""),
    "spaces": ((S + "  ").alias("serial"), "rewritten", "spaces", ""),
    "quotes": ((pl.lit('"') + S + '"').alias("serial"), "rewritten", "quotes", ""),
    "capitals": (P.str.to_uppercase().alias("operator"), "rewritten", "letters", ""),
    "another name": (
        K.replace({"Drill": "Borer"}).alias("kind"),
        "renamed",
        "Drill is now Borer",
        "",
    ),
    "other codes": (
        K.replace_strict({"Drill": "1", "Lathe": "2", "Press": "3", "Robot": "4"}).alias("kind"),
        "renamed",
        "Drill is now 1",
        "",
    ),
    "utc": ((W - pl.duration(hours=7)).alias("seen"), "shifted", "7 hours earlier", ""),
    "half an hour": (
        (W + pl.duration(minutes=330)).alias("seen"),
        "shifted",
        "5.5 hours later",
        "",
    ),
}
LOST: dict[str, tuple[pl.Expr, str, str]] = {
    "cut": (P.str.slice(0, 6).alias("operator"), "clipped", "6"),
    "no time of day": (W.dt.truncate("1d").alias("seen"), "rounded", "time of day"),
    "a ceiling": (N.clip(upper_bound=1200).alias("parts"), "clipped", "1200"),
    "whole degrees": (T.round(0).alias("temperature"), "rounded", "whole numbers"),
}


@pytest.mark.parametrize("name", MACHINES)
def test_accidents_that_can_be_turned_back(plant: Learned, name: str) -> None:
    change, rule, text, where = MACHINES[name]
    original = machines(40)
    broken = original.with_columns(change)
    result = look(plant, broken)
    first = result.incidents[0]
    assert (first.rule, first.where) == (rule, where), first.text
    assert text in first.text
    if rule != "odd-value":
        assert same(result.repaired, original)
        assert first.examples[0].startswith("row ")
    assert same(redo(broken, result), result.repaired)
    assert len(result.incidents) == 1, [item.text for item in result.incidents]


@pytest.mark.parametrize("name", LOST)
def test_accidents_that_lose_something(plant: Learned, name: str) -> None:
    change, rule, text = LOST[name]
    result = look(plant, machines(41).with_columns(change))
    first = result.incidents[0]
    assert first.rule == rule, first.text
    assert text in first.text
    assert first.lost
    assert not first.code


WRITTEN: dict[str, tuple[str, Callable[[pl.DataFrame], pl.Expr], str]] = {
    "unix": ("seen", lambda _: W.dt.epoch("s"), "seconds since 1970"),
    "unix text": ("seen", lambda _: W.dt.epoch("ms").cast(pl.String), "milliseconds since 1970"),
    "excel": ("due", lambda _: (D.dt.epoch("d") + 25569).cast(pl.String), "the days that Excel"),
    "german": ("due", lambda _: D.dt.strftime("%d.%m.%Y"), "31.12.2026"),
    "american": ("due", lambda _: D.dt.strftime("%m/%d/%Y"), "12/31/2026"),
    "some rows": (
        "due",
        lambda frame: (
            pl.when(pl.int_range(pl.len()) < len(frame) // 2)
            .then(D.cast(pl.String))
            .otherwise(D.dt.strftime("%d/%m/%Y"))
        ),
        "in some rows",
    ),
    "clock": ("seen", lambda _: W.dt.strftime("%d.%m.%Y %H:%M:%S"), "31.12.2026 23:59:59"),
    "currency": ("balance", lambda _: B.cast(pl.String) + " EUR", "a unit, a currency"),
    "thousands": (
        "parts",
        lambda _: N.cast(pl.String).str.replace(r"^(\d)(\d{3})$", "$1,$2"),
        "commas between the thousands",
    ),
}


@pytest.mark.parametrize("name", WRITTEN)
def test_values_that_are_written_differently(plant: Learned, name: str) -> None:
    column, change, text = WRITTEN[name]
    original = machines(42)
    broken = original.with_columns(change(original).alias(column))
    result = look(plant, broken)
    first = result.incidents[0]
    assert (first.rule, first.columns) == ("type", (column,))
    assert text in first.text
    assert same(result.repaired, original)
    assert same(redo(broken, result), original)


def test_day_and_month_in_the_wrong_order(plant: Learned) -> None:
    original = machines(43)
    swapped = original.with_columns(
        pl.when(D.dt.day() <= 12)
        .then(D.dt.strftime("%Y-%d-%m").str.to_date("%Y-%m-%d", strict=False))
        .otherwise(D)
        .alias("due")
    )
    first = look(plant, swapped).incidents[0]
    assert "day and month are swapped" in first.text


def test_quiet_days_are_quiet(shop: Learned, plant: Learned) -> None:
    for day in range(30, 60):
        assert not look(shop, demo.day(day)).incidents, day
        assert not look(plant, machines(day)).incidents, day


def test_letters_are_only_repaired_if_they_were_broken() -> None:
    assert repair_letters("MÃ¼nchen") == "München"
    assert repair_letters("München") == "München"
    assert repair_letters("Łódź") == "Łódź"
    assert repair_letters("plain") == "plain"
