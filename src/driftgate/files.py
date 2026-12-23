"""Reads and writes tables. CSV files have no types, so theirs are found out here."""

from __future__ import annotations

import glob
from collections.abc import Callable, Iterable
from pathlib import Path

import polars as pl

from driftgate.errors import DriftgateError

_READERS: dict[str, Callable[[Path], pl.DataFrame]] = {
    ".csv": lambda path: _read_text(path, ","),
    ".tsv": lambda path: _read_text(path, "\t"),
    ".parquet": pl.read_parquet,
    ".pq": pl.read_parquet,
    ".arrow": pl.read_ipc,
    ".jsonl": pl.read_ndjson,
    ".ndjson": pl.read_ndjson,
}
# What people write into a number column when there is no number. In a text column the same
# letters can be a value: NA is also Namibia.
_EMPTY = ["NA", "N/A", "n/a", "NULL", "null", "None", "NaN", "nan", "-", ""]

_INTEGER = r"^[+-]?(0|[1-9][0-9]{0,17})$"
_DECIMAL = r"^[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?$"
_LEADING_ZERO = r"^[+-]?0[0-9]"
_DATE = r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$"
_TIME = (
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}(:[0-9]{2}(\.[0-9]+)?)?"
    r"(Z|[+-][0-9]{2}:?[0-9]{2})?$"
)
_LOGICAL = r"^(true|false|True|False|TRUE|FALSE)$"


def suffix_of(path: Path) -> str:
    """The format, also of `orders.csv.gz`."""
    name = path.name.removesuffix(".gz") if path.name.endswith(".csv.gz") else path.name
    return Path(name).suffix.lower()


def read(path: Path) -> pl.DataFrame:
    reader = _READERS.get(suffix_of(path))
    if not reader:
        known = ", ".join(sorted(_READERS))
        raise DriftgateError(f"{path}: unknown format, these are known: {known}")
    try:
        frame = reader(path)
    except (OSError, pl.exceptions.PolarsError) as error:
        if isinstance(error, pl.exceptions.NoDataError):
            raise DriftgateError(f"{path} is empty") from None
        first = str(error).strip().splitlines()[0]
        raise DriftgateError(f"cannot read {path}: {first}") from None
    return _flat(frame)


def _read_text(path: Path, separator: str) -> pl.DataFrame:
    """Everything as text, because the way a value is written can be what went wrong."""
    frame = pl.read_csv(path, separator=separator, infer_schema=False)
    return frame.with_columns(pl.all().replace("", None))


def _flat(frame: pl.DataFrame) -> pl.DataFrame:
    """Categories, decimals and zoned times have simpler twins that compare equal."""
    casts = []
    for name, dtype in frame.schema.items():
        if isinstance(dtype, pl.Categorical | pl.Enum):
            casts.append(pl.col(name).cast(pl.String))
        elif isinstance(dtype, pl.Decimal):
            casts.append(pl.col(name).cast(pl.Float64))
        elif isinstance(dtype, pl.Datetime) and dtype.time_zone:
            casts.append(pl.col(name).dt.convert_time_zone("UTC").dt.replace_time_zone(None))
    return frame.with_columns(casts)


def is_text_file(path: Path) -> bool:
    return suffix_of(path) in {".csv", ".tsv"}


def typed(frame: pl.DataFrame) -> pl.DataFrame:
    """Gives text columns the type that all of their values have."""
    casts = []
    for name, dtype in frame.schema.items():
        if dtype == pl.String:
            found = _type_of(frame[name])
            if found is not None:
                casts.append(cast_text(pl.col(name), found).alias(name))
    return frame.with_columns(casts)


def filled(text: pl.Expr) -> pl.Expr:
    """The text without spaces around it, or nothing if it stands for nothing."""
    text = text.str.strip_chars()
    return pl.when(text.is_in(_EMPTY)).then(None).otherwise(text)


def _type_of(values: pl.Series) -> pl.DataType | type[pl.DataType] | None:
    text = values.to_frame("v").select(filled(pl.col("v")).alias("v")).to_series().drop_nulls()
    if text.is_empty():
        return None

    def every(pattern: str) -> bool:
        return bool(text.head(100).str.contains(pattern).all() and text.str.contains(pattern).all())

    if every(_INTEGER):
        return pl.Int64
    if every(_DECIMAL) and not text.str.contains(_LEADING_ZERO + "+[0-9.]*$").any():
        return pl.Float64
    if every(_DATE) and text.str.to_date(strict=False).null_count() == 0:
        return pl.Date
    if every(_TIME) and _to_time(text.to_frame("v"), "v").null_count() == 0:
        return pl.Datetime("us")
    if every(_LOGICAL):
        return pl.Boolean
    return None


def _to_time(frame: pl.DataFrame, name: str) -> pl.Series:
    return frame.select(cast_text(pl.col(name), pl.Datetime("us")).alias(name)).to_series()


def cast_text(text: pl.Expr, dtype: pl.DataType | type[pl.DataType]) -> pl.Expr:
    """Text to a type. What cannot be converted becomes null."""
    text = filled(text)
    if dtype == pl.Boolean:
        lower = text.str.to_lowercase()
        return pl.when(lower == "true").then(True).when(lower == "false").then(False)
    if dtype == pl.Date:
        return text.str.to_date("%Y-%m-%d", strict=False)
    if isinstance(dtype, pl.Datetime):
        zone = r"(Z|[+-][0-9]{2}:?[0-9]{2})$"
        plain = text.str.replace(zone, "").str.replace("T", " ", literal=True)
        plain = pl.when(plain.str.len_chars() == 16).then(plain + ":00").otherwise(plain)
        local = plain.str.to_datetime("%Y-%m-%d %H:%M:%S%.f", time_unit="us", strict=False)
        sign = pl.when(text.str.contains(r"-[0-9]{2}:?[0-9]{2}$")).then(-1).otherwise(1)
        minutes = (
            text.str.extract(r"[+-]([0-9]{2}):?[0-9]{2}$").cast(pl.Int64) * 60
            + text.str.extract(r"[+-][0-9]{2}:?([0-9]{2})$").cast(pl.Int64)
        ).fill_null(0)
        has_zone = text.str.contains(r":[0-9]{2}.*[+-][0-9]{2}:?[0-9]{2}$")
        offset = pl.when(has_zone).then(sign * minutes).otherwise(0)
        return local - pl.duration(minutes=offset)
    return text.cast(dtype, strict=False)


def write(frame: pl.DataFrame, path: Path) -> None:
    writers: dict[str, Callable[[Path], object]] = {
        ".csv": frame.write_csv,
        ".tsv": lambda target: frame.write_csv(target, separator="\t"),
        ".parquet": frame.write_parquet,
        ".pq": frame.write_parquet,
        ".arrow": frame.write_ipc,
        ".jsonl": frame.write_ndjson,
        ".ndjson": frame.write_ndjson,
    }
    writer = writers.get(path.suffix.lower())
    if not writer:
        raise DriftgateError(f"{path}: unknown format, these are known: {', '.join(writers)}")
    try:
        writer(path)
    except OSError as error:
        raise DriftgateError(f"cannot write {path}: {error}") from None


def find(names: Iterable[str]) -> list[Path]:
    """Files, folders and patterns, in the order of their names."""
    found: list[Path] = []
    for name in names:
        path = Path(name)
        if path.is_dir():
            inside = (one for one in path.iterdir() if suffix_of(one) in _READERS)
            found += sorted(inside)
        elif path.exists():
            found.append(path)
        else:
            matches = sorted(Path(one) for one in glob.glob(name, recursive=True))  # noqa: PTH207
            if not matches:
                raise DriftgateError(f"{name}: no such file")
            found += matches
    if not found:
        raise DriftgateError("no data files there")
    return found
