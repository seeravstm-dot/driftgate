from __future__ import annotations

import datetime as dt
import gzip
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from driftgate import contract as contracts
from driftgate import demo, files, relations, rules
from driftgate import reference as references
from driftgate.buckets import NEW, NULL, Kind, aspects_of, clock, kind_of, number
from driftgate.contract import ColumnRule, Contract
from driftgate.errors import DriftgateError
from driftgate.learn import from_frame, learn
from driftgate.noise import Habit, moved
from driftgate.reference import EVERYWHERE, Where
from tests.helpers import learned_machines, look, machines, same

# ---- buckets ---------------------------------------------------------------------------------


def labels(values: pl.Series, others: pl.Series | None = None) -> list[str]:
    aspect = aspects_of("x", values, kind_of(values))[0]
    seen = values if others is None else others
    return pl.DataFrame({"x": seen}).select(aspect.bucket()).to_series().to_list()


def test_kinds() -> None:
    assert kind_of(pl.Series([1, 2, 3])) is Kind.number
    assert kind_of(pl.Series(["a", "b"] * 50)) is Kind.category
    assert kind_of(pl.Series([f"n{i}" for i in range(200)])) is Kind.text
    assert kind_of(pl.Series([True, False])) is Kind.category
    assert kind_of(pl.Series([dt.date(2026, 1, 1)])) is Kind.time
    assert kind_of(pl.Series([[1], [2]])) is Kind.other


def test_a_value_that_is_never_seen_has_its_own_bucket() -> None:
    usual = pl.Series([float(i) for i in range(1000)])
    found = labels(usual, pl.Series([-5.0, 0.0, 999.0, 1000.0, None, float("nan")]))
    assert found[0].startswith("under")
    assert found[3].startswith("over")
    assert found[4:] == [NULL, NULL]
    assert not found[1].startswith("under")
    assert not found[2].startswith("over")
    assert labels(pl.Series(["a", "b"] * 20), pl.Series(["a", "c"])) == ["a", f"{NEW}c"]


def test_frequent_numbers_do_not_share_a_bucket() -> None:
    values = pl.Series([0] * 500 + list(range(1, 501)))
    found = labels(values, pl.Series([0, 1]))
    assert found[0] == "0"
    assert found[1] != "0"


def test_numbers_are_written_as_people_do() -> None:
    assert [number(value) for value in (0, 5.0, 2.5, 1234.5678, 0.000123, -7.25)] == [
        "0",
        "5",
        "2.5",
        "1235",
        "0.000123",
        "-7.25",
    ]
    assert number(-5e-324) == "0"
    assert (clock(7.883), clock(-1e-9), clock(24.0)) == ("07:53", "00:00", "24:00")


# ---- noise -----------------------------------------------------------------------------------


def test_the_distance_is_the_share_of_rows_that_moved() -> None:
    one, two = np.array([50.0, 50.0, 0.0]), np.array([500.0, 250.0, 250.0])
    assert float(moved(one, two)) == pytest.approx(0.25)
    assert float(moved(one, one * 7)) == 0


def test_the_limit_follows_the_files() -> None:
    dice = np.random.default_rng(1)
    calm = Habit(np.array([dice.multinomial(2000, [0.5, 0.3, 0.2]) for _ in range(30)], float))
    shares = dice.dirichlet([5, 3, 2], 30)
    wild = Habit(np.array([dice.multinomial(2000, share) for share in shares], float))
    assert calm.limit(2000) < 0.08
    assert wild.limit(2000) > 2 * calm.limit(2000)
    # A small file differs by chance.
    assert calm.limit(50) > calm.limit(2000)
    assert calm.typical(2000) <= calm.limit(2000)


# ---- files -----------------------------------------------------------------------------------


def test_every_format_gives_the_same_frame(tmp_path: Path) -> None:
    frame = demo.day(1).head(50)
    for name in ("a.csv", "a.tsv", "a.parquet", "a.arrow", "a.jsonl"):
        files.write(frame, tmp_path / name)
    with gzip.open(tmp_path / "a.csv.gz", "wb") as target:
        target.write((tmp_path / "a.csv").read_bytes())
    for path in files.find([str(tmp_path)]):
        assert files.typed(files.read(path)).equals(frame), path.name
    assert len(files.find([str(tmp_path / "*.csv*")])) == 2


def test_text_gets_a_type_only_if_all_values_fit() -> None:
    frame = files.typed(
        pl.DataFrame(
            {
                "whole": ["1", " 2", "N/A"],
                "money": ["1.5", "2", None],
                "zip": ["01067", "10115", "20095"],
                "day": ["2026-01-31", "2026-02-01", ""],
                "bad_day": ["2026-02-31", "2026-02-01", ""],
                "stamp": ["2026-01-31T10:00:00Z", "2026-01-31 12:00:00+02:00", "2026-01-31 10:00"],
                "yes": ["true", "False", None],
                "mixed": ["1", "x", "2"],
            }
        )
    )
    assert frame.schema == {
        "whole": pl.Int64,
        "money": pl.Float64,
        "zip": pl.String,
        "day": pl.Date,
        "bad_day": pl.String,
        "stamp": pl.Datetime("us"),
        "yes": pl.Boolean,
        "mixed": pl.String,
    }
    assert frame["whole"].to_list() == [1, 2, None]
    assert frame["stamp"].to_list() == [dt.datetime(2026, 1, 31, 10)] * 3


def test_files_that_cannot_be_read(tmp_path: Path) -> None:
    with pytest.raises(DriftgateError, match="no such file"):
        files.find(["nothing.csv"])
    with pytest.raises(DriftgateError, match="no data files"):
        files.find([str(tmp_path)])
    broken = tmp_path / "x.parquet"
    broken.write_bytes(b"not parquet")
    with pytest.raises(DriftgateError, match=r"x\.parquet"):
        files.read(broken)
    with pytest.raises(DriftgateError, match="unknown format"):
        files.write(pl.DataFrame({"a": [1]}), tmp_path / "x.doc")


# ---- relations and the contract --------------------------------------------------------------


def test_relations_between_columns() -> None:
    found = relations.find(demo.learned(100_000).reference.frame)
    assert "ABS(total - (net + shipping)) < 0.0055" in found
    assert "ABS(net - (quantity * unit_price)) < 0.0055" in found
    assert "ordered_at <= delivery" in found
    for condition in found:
        broken = rules.check(
            demo.day(50), Contract(name="x", reference="x", columns={}, always=[condition])
        )
        assert not broken, condition


def test_columns_that_have_nothing_to_do_with_each_other() -> None:
    dice = np.random.default_rng(3)
    frame = pl.DataFrame({name: dice.normal(0, 1, 500) for name in "abcd"})
    assert relations.find(frame) == []


def test_a_contract_survives_the_file(tmp_path: Path) -> None:
    contract = demo.learned(100_000).contract
    path = tmp_path / "orders.contract.yaml"
    path.write_text(contracts.dump(contract, "30 files", 25_000), encoding="utf-8")
    assert contracts.load(path) == contract


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("name: [", "cannot read"),
        ("name: x\nreference: y\ncolums: {}", "did you mean columns"),
        ("name: x\nreference: y\ncolumns: {a: {type: text, mxa: 3}}", "did you mean max"),
        ("name: x\nreference: y\ncolumns: {a: {type: money}}", r"columns\.a\.type"),
        ("name: x\nreference: y\ncolumns: {}\nalways: ['a ==== b']", "is not a condition"),
        ("driftgate: 9\nname: x\nreference: y\ncolumns: {}", "driftgate"),
    ],
)
def test_mistakes_in_a_contract(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "x.contract.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(DriftgateError, match=message):
        contracts.load(path)


def test_rules_that_were_written_by_hand() -> None:
    frame = pl.DataFrame(
        {"id": ["a", "a", "b"], "price": [1.0, -2.0, 9.0], "mail": ["x@y", None, None]}
    )
    contract = Contract.model_validate(
        {
            "name": "x",
            "reference": "x",
            "rows": {"min": 5},
            "unique": [["id"]],
            "columns": {
                "id": {"type": "text", "values": ["a"]},
                "price": {"type": "number", "min": 0, "max": 5},
                "mail": {"type": "text", "empty": 0.5, "shapes": ["a@b"]},
            },
            "always": ["price * 2 > 0"],
        }
    )
    broken = {item.key[0]: item for item in rules.check(frame, contract)}
    assert set(broken) == {"rows", "unique", "range", "value", "empty", "shape", "always"}
    assert broken["always"].examples[0].startswith("row 2")
    ranges = [item for item in rules.check(frame, contract) if item.rule == "range"]
    assert [item.rows for item in ranges] == [1, 1]


# ---- the reference ---------------------------------------------------------------------------


def test_a_reference_survives_the_file(tmp_path: Path) -> None:
    known = demo.learned(100_000).reference
    references.save(known, tmp_path / "x.parquet")
    again = references.load(tmp_path / "x.parquet")
    assert again.frame.equals(known.frame)
    aspect = known.aspects("unit_price")[0]
    assert again.gap(aspect, demo.day(40)).limit == known.gap(aspect, demo.day(40)).limit


def test_a_reference_without_the_marks_is_refused(tmp_path: Path) -> None:
    pl.DataFrame({"a": [1]}).write_parquet(tmp_path / "x.parquet")
    with pytest.raises(DriftgateError):
        references.load(tmp_path / "x.parquet")


def test_places() -> None:
    frame = pl.DataFrame({"shop": ["PL", "DE", None], "x": [1, 2, 3]})
    assert frame.filter(Where("shop", ("PL",)).mask)["x"].to_list() == [1]
    assert frame.filter(Where(from_row=1).mask)["x"].to_list() == [2, 3]
    assert len(frame.filter(EVERYWHERE.mask)) == 3
    assert Where("shop", ("PL", "DE")).text == "where shop is PL or DE"


def test_a_strange_day_in_the_reference_is_named() -> None:
    days = [demo.day(i).with_columns(pl.lit(f"day {i}").alias(references.BATCH)) for i in range(20)]
    days[7] = days[7].with_columns(pl.col("weight_kg") * 1000)
    known = from_frame(pl.concat(days), "orders", 100_000)
    strange = known.reference.unusual()
    assert strange[0][:2] == ("day 7", "weight_kg")


def test_learning_day_by_day(tmp_path: Path) -> None:
    pl.concat([demo.day(i) for i in range(10)]).write_csv(tmp_path / "all.csv")
    known = learn([tmp_path / "all.csv"], "orders", 100_000, "ordered_at", "day")
    assert known.batches == 10
    assert known.contract.batches is not None
    assert known.contract.batches.every == "day"


# ---- what a check says -----------------------------------------------------------------------


def test_the_same_file_again() -> None:
    known = learned_machines()
    result = look(known, machines(3), "machines-copy.csv")
    assert result.incidents[0].text == "exactly the same rows as day 3"


def test_a_limit_that_was_set_by_hand() -> None:
    known = learned_machines()
    broken = machines(30).with_columns(pl.col("balance") * 100)
    rule = known.contract.columns["balance"]
    columns = {**known.contract.columns, "balance": ColumnRule(type="number", drift="off")}
    known.contract.columns = columns
    assert not look(known, broken).incidents
    columns["balance"] = rule.model_copy(update={"drift": 0.0, "min": None, "max": None})
    assert look(known, machines(30)).incidents


def test_columns_that_are_missing_or_new() -> None:
    known = learned_machines()
    frame = machines(31).drop("operator").with_columns(pl.lit("x").alias("comment"))
    found = {item.rule: item for item in look(known, frame).incidents}
    assert found["missing-column"].text == "there is no column operator"
    assert found["new-column"].severity == "warning"


def test_a_small_or_empty_file_is_only_checked_by_rules() -> None:
    known = learned_machines()
    empty = look(known, machines(32).clear())
    assert [item.rule for item in empty.incidents] == ["rows"]
    few = look(known, machines(32).head(10))
    assert [item.rule for item in few.incidents] == ["rows"]
    assert not few.scores


@pytest.mark.parametrize("accident", [0, 1, 4, 6, 9, 13], ids=lambda i: demo.ACCIDENTS[i].rule)
def test_a_large_file_is_explained_from_some_of_its_rows(accident: int) -> None:
    known = demo.learned(100_000)
    # Many days, but all of them on the same date, as in one large file.
    times = pl.col("ordered_at", "delivery")
    days = [demo.day(40 + i).with_columns(times - pl.duration(days=i)) for i in range(130)]
    numbers = pl.int_range(pl.len()).cast(pl.String).str.zfill(8).alias("order_id")
    large = pl.concat(days).sample(fraction=1, shuffle=True, seed=1).with_columns(numbers)
    assert len(large) > 80_000
    what = demo.ACCIDENTS[accident]
    result = look(known, what.do(large))
    item = next(item for item in result.incidents if item.rule == what.rule)
    assert what.where.partition(" row")[0] in item.where
    if item.code and what.column != "city":
        assert same(result.repaired.select(what.column), large.select(what.column))


def test_two_accidents_at_once() -> None:
    known = learned_machines()
    original = machines(33)
    broken = original.with_columns(
        pl.col("balance") * 100, pl.col("seen") + pl.duration(hours=5)
    ).rename({"kind": "Kind"})
    result = look(known, broken)
    assert {item.rule for item in result.incidents} == {"scaled", "shifted", "renamed-column"}
    assert same(result.repaired, original)
