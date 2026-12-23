"""The contract: a YAML file that people read, change and keep in git."""

from __future__ import annotations

import difflib
from pathlib import Path
from typing import Annotated, Literal

import polars as pl
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from driftgate.errors import DriftgateError

TypeName = Literal["integer", "number", "text", "boolean", "date", "time", "other"]
Every = Literal["value", "day", "week", "month"]
Share = Annotated[float, Field(ge=0, le=1)]

DTYPES: dict[str, pl.DataType | type[pl.DataType]] = {
    "integer": pl.Int64,
    "number": pl.Float64,
    "text": pl.String,
    "boolean": pl.Boolean,
    "date": pl.Date,
    "time": pl.Datetime("us"),
}


def type_name(dtype: pl.DataType) -> TypeName:
    if dtype.is_integer():
        return "integer"
    if dtype.is_float():
        return "number"
    for name, known in DTYPES.items():
        if dtype == known or (name == "time" and isinstance(dtype, pl.Datetime)):
            return name  # type: ignore[return-value]
    return "other"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ColumnRule(_Strict):
    type: TypeName
    optional: bool = False
    # The largest share of empty values.
    empty: Share | Literal["never"] = 1.0
    min: float | None = None
    max: float | None = None
    # No date may be further from the middle of its file.
    days: float | None = None
    values: list[str] | None = None
    # Texts as patterns: A for capital letters, a for small ones, 9 for digits.
    shapes: list[str] | None = None
    # The share of rows that may move. Without it, the reference decides.
    drift: Share | Literal["off"] | None = None

    @property
    def most_empty(self) -> float:
        return 0.0 if self.empty == "never" else self.empty


class Batches(_Strict):
    """One file can hold many days. Every one of them is checked on its own."""

    column: str
    every: Every = "value"

    def key(self) -> pl.Expr:
        column = pl.col(self.column)
        units = {"day": "1d", "week": "1w", "month": "1mo"}
        if self.every == "value":
            return column.cast(pl.String)
        return column.dt.truncate(units[self.every]).dt.date().cast(pl.String)


class Rows(_Strict):
    min: int | None = None
    max: int | None = None


class Contract(_Strict):
    driftgate: Literal[1] = 1
    name: str
    reference: str
    batches: Batches | None = None
    rows: Rows = Rows()
    unique: list[list[str]] = Field(default_factory=list)
    columns: dict[str, ColumnRule]
    always: list[str] = Field(default_factory=list)

    @field_validator("always")
    @classmethod
    def _readable(cls, conditions: list[str]) -> list[str]:
        for text in conditions:
            try:
                pl.sql_expr(text)
            except pl.exceptions.PolarsError as error:
                raise ValueError(f"{text!r} is not a condition: {error}") from None
        return conditions


_HEAD = """\
# What a good {name} file looks like. Learned from {batches}, {rows:,} rows.
# Change it by hand where you know better. Conditions under "always" are SQL.
"""


def dump(contract: Contract, batches: str, rows: int) -> str:
    data = contract.model_dump(exclude_none=True)
    for column in data["columns"].values():
        if not column["optional"]:
            del column["optional"]
        if column["empty"] == 1.0:
            del column["empty"]
        for name in ("min", "max", "days"):
            if name in column and float(column[name]).is_integer():
                column[name] = int(column[name])
    for name in ("rows", "unique", "always"):
        if not data[name]:
            del data[name]
    return _HEAD.format(name=contract.name, batches=batches, rows=rows) + yaml.dump(
        data, Dumper=_Dumper, sort_keys=False, allow_unicode=True, width=100
    )


class _Dumper(yaml.SafeDumper):
    """Rules of one column on one line, as long as they fit."""


def _mapping(dumper: _Dumper, data: dict[str, object]) -> yaml.Node:
    flat = "type" in data
    return dumper.represent_mapping("tag:yaml.org,2002:map", data.items(), flow_style=flat)


def _sequence(dumper: _Dumper, data: list[object]) -> yaml.Node:
    short = all(isinstance(item, str) and " " not in item for item in data)
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=short)


_Dumper.add_representer(dict, _mapping)
_Dumper.add_representer(list, _sequence)


def load(path: Path) -> Contract:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return Contract.model_validate(data)
    except FileNotFoundError:
        raise DriftgateError(f"{path}: no such file") from None
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as error:
        raise DriftgateError(f"cannot read {path}: {error}") from None
    except ValidationError as error:
        # A name with a typo explains the name that is missing.
        problems = sorted(error.errors(), key=lambda item: item["type"] != "extra_forbidden")
        first = problems[0]
        place = ".".join(str(part) for part in first["loc"]) or "file"
        hint = ""
        if first["type"] == "extra_forbidden":
            near = difflib.get_close_matches(str(first["loc"][-1]), _KEYS, 1)
            hint = f", did you mean {near[0]}?" if near else ""
        raise DriftgateError(f"{path}: {place}: {first['msg']}{hint}") from None


_KEYS = [*ColumnRule.model_fields, *Contract.model_fields, *Batches.model_fields]
