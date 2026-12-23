"""Daily exports of a shop. Thirty good ones to learn from, then one accident after another."""

from __future__ import annotations

import datetime as dt
import random
from collections.abc import Callable
from dataclasses import dataclass

import polars as pl

from driftgate.check import Result, check
from driftgate.learn import Learned, from_frame
from driftgate.reference import BATCH

_START = dt.date(2026, 3, 2)
_SHOPS = {"DE": 0.34, "FR": 0.21, "PL": 0.18, "NL": 0.12, "IT": 0.1, "ES": 0.05}
_CITIES = {
    "DE": ["München", "Köln", "Berlin", "Hamburg"],
    "FR": ["Paris", "Orléans", "Lyon"],
    "PL": ["Kraków", "Gdańsk", "Łódź", "Warszawa"],
    "NL": ["Utrecht", "Rotterdam"],
    "IT": ["Milano", "Forlì"],
    "ES": ["Málaga", "Madrid"],
}
_PAYMENTS = {"card": 0.52, "paypal": 0.27, "invoice": 0.16, "gift": 0.05}
_NAMES = ["anna", "jo", "marek", "lucie", "tom", "ines", "piet", "chiara", "sam", "eva"]
_HOURS = [1, 1, 1, 1, 1, 2, 4, 9, 14, 18, 20, 22, 24, 22, 20, 20, 22, 26, 32, 38, 36, 26, 12, 4]


def _pick(rng: random.Random, weights: dict[str, float]) -> str:
    return rng.choices(list(weights), list(weights.values()))[0]


def day(number: int) -> pl.DataFrame:
    """The orders of one day. Weekends are quieter and people buy other things."""
    rng = random.Random(f"shop {number}")
    date = _START + dt.timedelta(days=number)
    weekend = date.weekday() >= 5
    rows = []
    size = int(rng.gauss(620 if weekend else 900, 45))
    seconds = sorted(
        rng.choices(range(24), _HOURS)[0] * 3600 + rng.randrange(3600) for _ in range(size)
    )
    for i, second in enumerate(seconds):
        shop = _pick(rng, _SHOPS)
        ordered = dt.datetime.combine(date, dt.time()) + dt.timedelta(seconds=second)
        quantity = rng.choices([1, 2, 3, 4, 6], [60, 22, 10, 5, 3])[0]
        price = round(min(480.0, rng.lognormvariate(3.35 if weekend else 3.2, 0.7)) + 1, 2)
        net = round(quantity * price, 2)
        shipping = rng.choices([0.0, 3.9, 4.9, 8.5], [40 if net > 60 else 8, 30, 25, 10])[0]
        rows.append(
            {
                "order_id": f"{number * 2000 + i + 41_000:08d}",
                "ordered_at": ordered,
                "shop": shop,
                "city": rng.choice(_CITIES[shop]),
                "email": f"{rng.choice(_NAMES)}{rng.randrange(10, 9999)}@example.com",
                "payment": _pick(rng, _PAYMENTS),
                "sku": f"KT-{rng.randrange(1000, 1400)}",
                "quantity": quantity,
                "unit_price": price,
                "net": net,
                "shipping": shipping,
                "total": round(net + shipping, 2),
                "weight_kg": round(rng.lognormvariate(-0.3, 0.6) * quantity, 3),
                "delivery": ordered.date() + dt.timedelta(days=rng.randrange(2, 13)),
                "rating": rng.choices([None, 5, 4, 3, 2, 1], [55, 24, 11, 5, 2, 3])[0],
            }
        )
    return pl.DataFrame(rows)


def _where(shop: str, column: str, change: pl.Expr) -> pl.Expr:
    return pl.when(pl.col("shop") == shop).then(change).otherwise(pl.col(column)).alias(column)


def _comma(column: str) -> pl.Expr:
    return pl.col(column).cast(pl.String).str.replace(".", ",", literal=True).alias(column)


def _garble(text: str) -> str:
    """UTF-8 that is read as Windows-1252, as old programs do it."""
    letters = []
    for byte in text.encode():
        try:
            letters.append(bytes([byte]).decode("cp1252"))
        except UnicodeDecodeError:
            letters.append(chr(byte))
    return "".join(letters)


@dataclass(frozen=True)
class Accident:
    """What somebody did to a file, and the incident that has to be found."""

    text: str
    rule: str
    column: str
    do: Callable[[pl.DataFrame], pl.DataFrame]
    where: str = ""


ACCIDENTS = [
    Accident(
        "the shop in Poland sends prices in cents",
        "scaled",
        "unit_price",
        lambda f: f.with_columns(_where("PL", "unit_price", pl.col("unit_price") * 100)),
        "shop is PL",
    ),
    Accident(
        "the server moved to another time zone",
        "shifted",
        "ordered_at",
        lambda f: f.with_columns(pl.col("ordered_at") + pl.duration(hours=6)),
    ),
    Accident(
        "somebody renamed a column",
        "renamed-column",
        "payment",
        lambda f: f.rename({"payment": "pay_type"}),
    ),
    Accident(
        "a new script writes missing ratings as 0",
        "filled",
        "rating",
        lambda f: f.with_columns(pl.col("rating").fill_null(0)),
    ),
    Accident(
        "shop codes are suddenly in small letters",
        "rewritten",
        "shop",
        lambda f: f.with_columns(pl.col("shop").str.to_lowercase()),
    ),
    Accident(
        "the French partner did not deliver",
        "one-value",
        "shop",
        lambda f: f.filter(pl.col("shop") != "FR"),
    ),
    Accident(
        "the scales switch to grams in the afternoon",
        "scaled",
        "weight_kg",
        lambda f: f.with_columns(
            pl.when(pl.int_range(pl.len()) >= 500)
            .then(pl.col("weight_kg") * 1000)
            .otherwise(pl.col("weight_kg"))
            .round(3)
            .alias("weight_kg")
        ),
        "from row 501 on",
    ),
    Accident(
        "the file went through Excel, zeros at the start are gone",
        "rewritten",
        "order_id",
        lambda f: f.with_columns(pl.col("order_id").str.strip_chars_start("0")),
    ),
    Accident(
        "the upload was repeated halfway",
        "repeated-rows",
        "",
        lambda f: pl.concat([f, f.tail(200)]),
    ),
    Accident(
        "city names were read in the wrong encoding",
        "encoding",
        "city",
        lambda f: f.with_columns(pl.col("city").map_elements(_garble, return_dtype=pl.String)),
    ),
    Accident(
        "two columns are in the wrong order",
        "swapped",
        "net",
        lambda f: f.with_columns(net=pl.col("shipping"), shipping=pl.col("net")),
    ),
    Accident(
        "prices with a decimal comma",
        "type",
        "unit_price",
        lambda f: f.with_columns(_comma("unit_price")),
    ),
    Accident(
        "dates in the American order",
        "type",
        "delivery",
        lambda f: f.with_columns(pl.col("delivery").dt.to_string("%m/%d/%Y")),
    ),
    Accident(
        "prices without cents",
        "rounded",
        "unit_price",
        lambda f: f.with_columns(pl.col("unit_price").round(0)),
    ),
]

GOOD = 30
QUIET = 12


def learned(rows: int) -> Learned:
    days = [day(i).with_columns(pl.lit(f"day {i + 1:02d}").alias(BATCH)) for i in range(GOOD)]
    return from_frame(pl.concat(days), "orders", rows)


def run(rows: int) -> list[tuple[Accident | None, Result, bool, bool]]:
    """Every file with its accident, if it was explained, and if the repair gave the original."""
    known = learned(rows)
    found: list[tuple[Accident | None, Result, bool, bool]] = []
    plan: list[Accident | None] = []
    for i, accident in enumerate(ACCIDENTS):
        plan += [None, accident] if i < QUIET else [accident]
    for i, one in enumerate(plan, start=GOOD):
        original = day(i)
        broken = one.do(original) if one else original
        result = check(f"day {i + 1}", broken, known.contract, known.reference)
        right = one is not None and any(
            item.rule == one.rule and one.column in (*item.columns, "") and one.where in item.where
            for item in result.incidents
        )
        found.append((one, result, right, _same(result.repaired, original)))
    return found


def _same(one: pl.DataFrame, two: pl.DataFrame) -> bool:
    if one.columns != two.columns and set(one.columns) == set(two.columns):
        one = one.select(two.columns)
    floats = [name for name, dtype in two.schema.items() if dtype.is_float()]
    if one.schema != two.schema:
        return False
    return one.with_columns(pl.col(floats).round(6)).equals(
        two.with_columns(pl.col(floats).round(6))
    )
