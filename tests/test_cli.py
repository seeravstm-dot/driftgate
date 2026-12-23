from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from driftgate import __version__, demo, report
from driftgate.check import Incident, Result, Severity
from driftgate.cli import main

Call = Callable[..., tuple[int, str, str]]


@pytest.fixture
def call(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> Call:
    def run(*arguments: str) -> tuple[int, str, str]:
        monkeypatch.setattr(sys, "argv", ["driftgate", *arguments])
        code = 0
        try:
            main()
        except SystemExit as stop:
            code = int(stop.code or 0)
        out, err = capsys.readouterr()
        return code, out, err

    return run


@pytest.fixture
def shop(tmp_path: Path, call: Call) -> Path:
    """A contract that was learned from 20 files, one good file and one broken."""
    good = tmp_path / "good"
    good.mkdir()
    for i in range(20):
        demo.day(i).write_csv(good / f"orders-{i:02}.csv")
    code, out, _ = call("learn", "good")
    assert code == 0
    assert "orders.contract.yaml: 15 columns, learned from 20 files" in out
    assert "always different: order_id" in out
    demo.day(30).write_csv(tmp_path / "fine.csv")
    demo.ACCIDENTS[0].do(demo.day(31)).write_csv(tmp_path / "cents.csv")
    return tmp_path


def test_a_good_file_passes(shop: Path, call: Call) -> None:
    code, out, _ = call("check", "fine.csv")
    assert (code, out.strip()) == (0, "1 file: 1 as always")
    assert shop.exists()


def test_a_broken_file_is_stopped_and_explained(shop: Path, call: Call) -> None:
    code, out, _ = call("check", "fine.csv", "cents.csv", "--html", "report.html")
    assert code == 1
    assert "unit_price: every value is 100 times larger" in out
    assert "where shop is PL" in out
    assert "also explains: unit_price is more than" in out
    assert "row 1" in out or "row 2" in out
    assert out.strip().endswith("2 files: 1 as always, 1 broken")
    page = (shop / "report.html").read_text(encoding="utf-8")
    assert "after the fix" in page
    assert not re.search(r"__[A-Z]+__", page)
    assert "http" not in page


def test_json_and_github(shop: Path, call: Call) -> None:
    code, out, _ = call("check", "cents.csv", "--format", "json", "--fail-on", "never")
    assert code == 0
    data: list[dict[str, Any]] = json.loads(out)
    assert data[0]["verdict"] == "error"
    assert data[0]["incidents"][0]["rule"] == "scaled"
    assert data[0]["repair"][0].startswith("rows.with_columns(unit_price=")
    assert data[0]["moved"]["quantity"]["share"] < data[0]["moved"]["quantity"]["normal"]
    _, out, _ = call("check", "cents.csv", "--format", "github")
    assert out.startswith("::error title=scaled::cents.csv: unit_price: every value")
    assert shop.exists()


def test_warnings_stop_only_if_they_should(shop: Path, call: Call) -> None:
    demo.day(32).with_columns(pl.lit("x").alias("note")).write_csv(shop / "note.csv")
    assert call("check", "note.csv")[0] == 0
    assert call("check", "note.csv", "--fail-on", "warning")[0] == 1


def test_the_same_file_twice(shop: Path, call: Call) -> None:
    demo.day(30).write_csv(shop / "fine-again.csv")
    code, out, _ = call("check", "fine.csv", "fine-again.csv")
    assert code == 1
    assert "exactly the same rows as fine.csv" in out


def test_repair(shop: Path, call: Call) -> None:
    code, _, err = call("repair", "cents.csv", "-o", "repaired.csv")
    assert code == 0
    assert "as good as new" in err
    repaired, original = pl.read_csv(shop / "repaired.csv"), demo.day(31)
    assert repaired["unit_price"].to_list() == original["unit_price"].to_list()
    assert call("check", "repaired.csv")[0] == 0


def test_a_repair_that_is_not_possible(shop: Path, call: Call) -> None:
    demo.day(33).with_columns(pl.col("unit_price").round(0)).write_csv(shop / "round.csv")
    code, _, err = call("repair", "round.csv", "-o", "out.csv")
    assert code == 1
    assert "some things are left" in err


def test_compare_without_a_contract(shop: Path, call: Call) -> None:
    code, out, _ = call("compare", "fine.csv", "cents.csv")
    assert code == 1
    assert "100 times larger" in out
    demo.day(34).write_csv(shop / "next.csv")
    assert call("compare", "fine.csv", "next.csv")[0] == 0


def test_learning_does_not_replace_anything(shop: Path, call: Call) -> None:
    code, _, err = call("learn", "good")
    assert code == 2
    assert "--force replaces it" in err
    assert call("learn", "good", "--force")[0] == 0
    assert shop.exists()


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("check", "x.csv"), "no contract here"),
        (("check", "x.csv", "-c", "no.yaml"), "no such file"),
        (("learn", "nothing-*.csv"), "no such file"),
        (("compare", "a.csv", "b.csv"), "no such file"),
        (("learn", "one.csv", "--by", "dya"), "dya"),
    ],
)
def test_mistakes(tmp_path: Path, call: Call, arguments: tuple[str, ...], message: str) -> None:
    demo.day(1).write_csv(tmp_path / "one.csv")
    code, _, err = call(*arguments)
    assert code == 2
    assert err.startswith("error: ")
    assert message in err


def test_settings(monkeypatch: pytest.MonkeyPatch, call: Call) -> None:
    monkeypatch.setenv("DRIFTGATE_PARALLEL", "0")
    code, _, err = call("demo")
    assert code == 2
    assert err.startswith("error: DRIFTGATE_PARALLEL:")


def test_version(call: Call) -> None:
    assert call("--version")[1].strip() == __version__


def test_the_demo(call: Call) -> None:
    code, out, _ = call("demo")
    assert code == 0
    assert "14 of 14 explained, 0 false alarms on 12 quiet days" in out


def test_the_report_escapes_what_is_in_the_files() -> None:
    bad = "<script>alert(1)</script>"
    item = Incident(bad, Severity.error, (bad,), bad, where=bad, examples=(bad,), code=bad)
    result = Result(bad, 10, [item], {bad: (0.5, 0.1)}, pl.DataFrame())
    page = report.render(bad, [result])
    assert bad not in page
    assert "&lt;script&gt;" in page
