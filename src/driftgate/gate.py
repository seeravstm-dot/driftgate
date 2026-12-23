"""Checks many files at once."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import polars as pl
import structlog

from driftgate import contract as contracts
from driftgate import reference as references
from driftgate.check import Incident, Result, Severity, check, split
from driftgate.contract import Contract
from driftgate.errors import DriftgateError
from driftgate.files import read
from driftgate.reference import Reference

log = structlog.get_logger()


def open_contract(path: Path | None) -> tuple[Contract, Reference]:
    if path is None:
        found = sorted(Path().glob("*.contract.yaml"))
        if len(found) != 1:
            what = "no contract here" if not found else "more than one contract here"
            raise DriftgateError(f"{what}, choose one with --contract")
        path = found[0]
    contract = contracts.load(path)
    reference = references.load(path.parent / contract.reference)
    unknown = [name for name in contract.columns if name not in reference.kinds]
    if unknown:
        # A column that was added by hand has rules, but nothing to compare it with.
        log.info("not in the reference", columns=unknown)
    return contract, reference


async def run(
    paths: list[Path],
    contract: Contract,
    reference: Reference,
    parallel: int,
    done: Callable[[Path], None] = lambda _: None,
) -> list[Result]:
    """Results in the order of the files. Polars works without the lock of Python."""
    gate = asyncio.Semaphore(parallel)

    async def one(path: Path) -> list[Result]:
        async with gate:
            results = await asyncio.to_thread(check_file, path, contract, reference)
        done(path)
        log.info("checked", file=str(path), batches=len(results))
        return results

    groups = await asyncio.gather(*(one(path) for path in paths))
    results = [result for group in groups for result in group]
    _same_again(results)
    return results


def check_file(path: Path, contract: Contract, reference: Reference) -> list[Result]:
    frame = read(path)
    return [
        check(name, part, contract, reference) for name, part in split(frame, path.name, contract)
    ]


def _same_again(results: list[Result]) -> None:
    """A file that was sent twice looks perfectly normal."""
    seen: dict[str, str] = {}
    for result in results:
        if not result.rows:
            continue
        twin = seen.setdefault(result.fingerprint, result.name)
        if twin != result.name:
            text = f"exactly the same rows as {twin}"
            again = Incident("same-again", Severity.error, (), text, rows=result.rows, share=1.0)
            result.incidents.insert(0, again)


def as_json(results: list[Result]) -> str:
    data = [
        {
            "name": result.name,
            "rows": result.rows,
            "verdict": result.severity.value if result.severity else "ok",
            "incidents": [
                {key: value for key, value in asdict(item).items() if key != "picture"}
                for item in result.incidents
            ],
            "repair": list(result.steps),
            "moved": {
                name: {"share": round(share, 4), "normal": round(limit, 4)}
                for name, (share, limit) in result.scores.items()
            },
        }
        for result in results
    ]
    return json.dumps(data, indent=2, ensure_ascii=False)


def repaired(results: list[Result]) -> pl.DataFrame:
    return pl.concat([result.repaired for result in results], how="diagonal_relaxed")
