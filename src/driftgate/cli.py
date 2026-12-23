"""Command line."""

from __future__ import annotations

import asyncio
import os
import sys
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import polars as pl
import typer
from pydantic import ValidationError
from rich.console import Console
from rich.markup import escape
from rich.padding import Padding
from rich.table import Table
from rich.text import Text

from driftgate import __version__, demo, gate, logs, report
from driftgate import contract as contracts
from driftgate import learn as learning
from driftgate import reference as references
from driftgate.check import Incident, Result, Severity, check
from driftgate.contract import Every
from driftgate.errors import DriftgateError
from driftgate.files import find, typed, write
from driftgate.files import read as read_file
from driftgate.reference import BATCH
from driftgate.settings import Settings

app = typer.Typer(
    name="driftgate",
    help="Stops bad data files at the door, and says what happened to them.",
    add_completion=False,
    no_args_is_help=True,
    pretty_exceptions_enable=False,
)
_COLOURS = {Severity.error: "red", Severity.warning: "yellow"}

Files = Annotated[list[str], typer.Argument(help="Files, folders or patterns.", metavar="FILES...")]
ContractFile = Annotated[
    Path | None,
    typer.Option("--contract", "-c", help="The only *.contract.yaml here, if not given."),
]
Html = Annotated[Path | None, typer.Option("--html", help="Write a report with pictures.")]


class Format(StrEnum):
    text = "text"
    json = "json"
    github = "github"


class FailOn(StrEnum):
    error = "error"
    warning = "warning"
    never = "never"


def _version(value: bool) -> None:
    if value:
        typer.echo(__version__)
        raise typer.Exit


@app.callback()
def _start(
    _: Annotated[
        bool, typer.Option("--version", callback=_version, is_eager=True, help="Show the version.")
    ] = False,
) -> None:
    settings = Settings()
    logs.configure(settings.log_level, json_logs=settings.log_json)


def _console(*, stderr: bool = False) -> Console:
    return Console(stderr=stderr, highlight=False)


@app.command()
def learn(
    files: Files,
    name: Annotated[str | None, typer.Option(help="Name of the contract.")] = None,
    by: Annotated[
        str | None, typer.Option(help="Column that says which day a row is from.")
    ] = None,
    every: Annotated[Every | None, typer.Option(help="How long a batch is.")] = None,
    output: Annotated[
        Path, typer.Option("--output", "-o", help="Folder for the contract.")
    ] = Path(),
    force: Annotated[bool, typer.Option(help="Replace a contract that exists.")] = False,
) -> None:
    """Write a contract from good files. The more there are, the better it knows what is normal."""
    paths = find(files)
    name = name or paths[0].stem.split(".")[0].rstrip("0123456789-_.") or "data"
    target = output / f"{name}.contract.yaml"
    if target.exists() and not force:
        raise DriftgateError(f"{target} exists, --force replaces it")
    result = learning.learn(paths, name, Settings().reference_rows, by, every)
    output.mkdir(parents=True, exist_ok=True)
    kind = "batch" if by else "file"
    batches = f"{result.batches} {kind if result.batches == 1 else kind + ('es' if by else 's')}"
    target.write_text(contracts.dump(result.contract, batches, result.rows), "utf-8", newline="\n")
    references.save(result.reference, output / result.contract.reference)
    console = _console()
    rules = result.contract
    console.print(f"{target}: {len(rules.columns)} columns, learned from {batches}")
    for key in rules.unique:
        console.print(f"  always different: {escape(' and '.join(key))}")
    for condition in rules.always:
        console.print(f"  always true: {escape(condition)}")
    if result.batches == 1:
        console.print("  only one file: nobody knows yet how much files differ, so be careful")
    for batch, title, distance, other in result.reference.unusual()[:5]:
        text = f"  {batch} is strange itself: {title} moved by {distance:.0%}"
        console.print(escape(f"{text}, others up to {other:.0%}"), style="yellow")


@app.command("check")
def check_(
    files: Files,
    contract: ContractFile = None,
    output: Annotated[Format, typer.Option("--format", help="How to print.")] = Format.text,
    html: Html = None,
    fail_on: Annotated[FailOn, typer.Option(help="Exit with 1 from here on.")] = FailOn.error,
) -> None:
    """Say which files are not like the others, and what happened to them."""
    rules, reference = gate.open_contract(contract)
    paths = find(files)
    results = asyncio.run(_with_progress(paths, rules, reference))
    if output is Format.json:
        typer.echo(gate.as_json(results))
    elif output is Format.github:
        for result in results:
            for item in result.incidents:
                text = f"{item.text} {item.where}".strip().replace("%", "%25").replace("\n", "%0A")
                typer.echo(f"::{item.severity.value} title={item.rule}::{result.name}: {text}")
    else:
        show(_console(), results)
    if html:
        _save(html, report.render(rules.name, results))
    worst = {result.severity for result in results}
    if (fail_on is not FailOn.never and Severity.error in worst) or (
        fail_on is FailOn.warning and Severity.warning in worst
    ):
        raise typer.Exit(1)


async def _with_progress(
    paths: list[Path], rules: contracts.Contract, reference: references.Reference
) -> list[Result]:
    console = _console(stderr=True)
    with console.status("") as status:
        left = len(paths)

        def done(path: Path) -> None:
            nonlocal left
            left -= 1
            status.update(f"{escape(path.name)}, {left} to go")

        return await gate.run(paths, rules, reference, Settings().parallel, done)


def _save(path: Path, text: str) -> None:
    try:
        path.write_text(text, encoding="utf-8", newline="\n")
    except OSError as error:
        raise DriftgateError(f"cannot write {path}: {error.strerror}") from None
    _console(stderr=True).print(f"report: {escape(str(path))}", soft_wrap=True)


def show(console: Console, results: list[Result]) -> None:
    good = 0
    for result in results:
        if not result.incidents:
            good += 1
            continue
        console.print()
        console.print(Text(result.name, style="bold"), Text(f"{result.rows:,} rows", style="dim"))
        for item in result.incidents:
            _show_incident(console, item)
    console.print()
    broken = sum(result.severity is Severity.error for result in results)
    odd = len(results) - good - broken
    parts = [f"{good} as always"] + [
        f"{n} {word}" for n, word in ((odd, "unusual"), (broken, "broken")) if n
    ]
    word = "file" if len(results) == 1 else "files"
    console.print(Text(f"{len(results)} {word}: {', '.join(parts)}", style="bold"))


def _put(console: Console, text: Text) -> None:
    """Long lines stay in their column on a screen, and stay whole in a file."""
    if console.is_terminal:
        console.print(Padding(text, (0, 0, 0, 6), expand=False))
    else:
        console.print("      ", text, sep="", soft_wrap=True)


def _show_incident(console: Console, item: Incident) -> None:
    mark = "x" if item.severity is Severity.error else "!"
    line = Text(f"  {mark} ", style=_COLOURS[item.severity])
    line.append(item.text, style="default")
    if item.where:
        line.append(f" {item.where}", style="cyan")
    console.print(line, soft_wrap=not console.is_terminal)
    facts = report.facts_of(item)
    if facts:
        _put(console, Text(facts, style="dim"))
    if item.explains:
        _put(console, Text(f"also explains: {'; '.join(item.explains)}", style="dim"))
    if item.examples:
        _put(console, Text("; ".join(item.examples), style="dim"))
    if item.code:
        _put(console, Text(item.code, style="green"))


@app.command()
def repair(
    file: Annotated[Path, typer.Argument(help="One file.")],
    output: Annotated[Path, typer.Option("--output", "-o", help="Where to write the result.")],
    contract: ContractFile = None,
) -> None:
    """Turn back every accident that can be proven, and write the file as it should have been."""
    rules, reference = gate.open_contract(contract)
    if not file.exists():
        raise DriftgateError(f"{file}: no such file")
    results = gate.check_file(file, rules, reference)
    console = _console(stderr=True)
    show(console, results)
    write(gate.repaired(results), output)
    left = [item for result in results for item in result.incidents if not item.code]
    console.print(
        f"{escape(str(output))}: {'as good as new' if not left else 'some things are left'}"
    )
    if any(item.severity is Severity.error for item in left):
        raise typer.Exit(1)


@app.command()
def compare(
    old: Annotated[Path, typer.Argument(help="The file that was good.")],
    new: Annotated[Path, typer.Argument(help="The file to look at.")],
    html: Html = None,
) -> None:
    """Compare two files without a contract."""
    for path in (old, new):
        if not path.exists():
            raise DriftgateError(f"{path}: no such file")
    before = typed(read_file(old)).with_columns(pl.lit(old.name).alias(BATCH))
    learned = learning.from_frame(before, old.stem, Settings().reference_rows)
    result = check(new.name, read_file(new), learned.contract, learned.reference)
    show(_console(), [result])
    if html:
        _save(html, report.render(f"{old.name} and {new.name}", [result]))
    if result.severity is Severity.error:
        raise typer.Exit(1)


@app.command("demo")
def demo_(html: Html = None) -> None:
    """Break fourteen files of a small shop, and find out what happened to each of them."""
    console = _console()
    runs = demo.run(Settings().reference_rows)
    console.print(
        f"30 good days learned, then {len(demo.ACCIDENTS)} accidents and {demo.QUIET} quiet days"
    )
    console.print()
    grid = Table(box=None, pad_edge=False, padding=(0, 2, 0, 0))
    for title in ("", "what somebody did", "what driftgate says", "repaired"):
        grid.add_column(title)
    for accident, result, right, restored in runs:
        if accident is None:
            continue
        mark = Text("=", style="green") if right else Text("x", style="red")
        first = result.incidents[0] if result.incidents else None
        said = Text(f"{first.text} {first.where}".strip() if first else "nothing")
        after = "to the last value" if restored else "cannot be"
        grid.add_row(mark, accident.text, said, Text(after, style="green" if restored else "dim"))
    console.print(grid)
    console.print()
    explained = sum(right for accident, _, right, _ in runs if accident)
    false = sum(bool(result.incidents) for accident, result, _, _ in runs if accident is None)
    text = f"{explained} of {len(demo.ACCIDENTS)} explained, {false} false alarms"
    console.print(f"{text} on {demo.QUIET} quiet days", style="bold")
    if html:
        _save(html, report.render("A shop and its accidents", [result for _, result, _, _ in runs]))
    if explained < len(demo.ACCIDENTS) or false:
        raise typer.Exit(1)


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        app()
    except DriftgateError as error:
        typer.echo(f"error: {error}", err=True)
        sys.exit(2)
    except ValidationError as error:
        first = error.errors()[0]
        name = "DRIFTGATE_" + "_".join(str(part) for part in first["loc"]).upper()
        typer.echo(f"error: {name}: {first['msg']}", err=True)
        sys.exit(2)
    except KeyboardInterrupt:
        sys.exit(130)
    except BrokenPipeError:
        os._exit(0)
