# driftgate

**Stops bad data files at the door, and says what happened to them.**

[![CI](https://github.com/seeravstm-dot/driftgate/actions/workflows/ci.yml/badge.svg)](https://github.com/seeravstm-dot/driftgate/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab)](pyproject.toml)
[![Ruff](https://img.shields.io/badge/lint-ruff-d7ff64)](https://github.com/astral-sh/ruff)
[![Typed: mypy strict](https://img.shields.io/badge/typed-mypy%20strict-2a6db2)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

![A map of 26 files and what happened to one of them](docs/report.png)

## Why this exists

Somebody sends you a file every day. One day the prices of a single shop arrive in cents. The
file has the right columns, the right types and no empty cells, so every check is green, and the
mistake is found three weeks later in a report.

The usual answer is a drift score. It says `unit_price: PSI 0.31`, and it says something like that
every other day, because it does not know how much your files differ anyway. So people switch
it off.

driftgate does two things differently:

- **It learns what is normal from your own files.** If Mondays look different, Mondays
  are normal. There are no thresholds to choose.
- **It looks for the reason and proves it.** "Every value is 100 times larger where shop is PL" is
  only said if dividing those rows by 100 gives an ordinary day again. You get the sentence,
  the rows and the line of Polars that repairs them.

One accident also breaks many rules at once. They are listed under their cause, not as ten more alarms.

## Is it right?

Measured on [336,776 real flights](https://github.com/tidyverse/nycflights13) from New York in 2013.
Every day is compared with the 28 days before it.

**Real days as they are.** Nothing was planted, so nearly every alarm is a false one:

| 120 days | alarms |
|---|---|
| driftgate | **5** |
| population stability index above 0.2 | 76 |
| Kolmogorov-Smirnov test, p below 0.05 | 120 |

Three of the five are real: 9 February was the day after a blizzard, and on 5 and 10 December
about a fifth of the flights never arrived. The other two are an airline that had not
flown for four weeks.

**The same days with one planted accident**, everywhere, for one airline or from some row on:

| accident | planted | found | explained | restored |
|---|---|---|---|---|
| 100 times larger | 30 | 30 | 28 | 27 |
| seconds instead of minutes | 30 | 30 | 29 | 27 |
| kilometres instead of miles | 30 | 27 | 27 | 18 |
| empty values written as 0 | 23 | 20 | 20 | 20 |
| empty values written as -999 | 23 | 23 | 19 | 19 |
| another time zone | 30 | 28 | 26 | 22 |
| small letters | 30 | 30 | 30 | 30 |
| spaces at the end | 30 | 30 | 30 | 30 |
| a new name for one value | 30 | 30 | 29 | 28 |
| **all** | **256** | **248** | **238** | **221** |

"Explained" means the right cause, and "restored" means that the repaired column is equal to
the original, row by row. Kilometres were rounded when they were planted, so there one unit of
difference is allowed. [The script](benchmarks/flights.py) prints every case that was missed.

## Quick start

```bash
uv tool install git+https://github.com/seeravstm-dot/driftgate
driftgate learn good/*.csv
driftgate check incoming/ --html report.html
```

It reads CSV, TSV, gzipped CSV, Parquet, Arrow and JSON lines. The exit code is 1 if a file is
broken, so it can stand in front of a loader, in a cron job or in CI (`--format github`, `--format json`).

## Demo

`driftgate demo` needs no files of yours. It learns 30 days of a small shop, breaks 14 of the
next 26 and tries to find out what somebody did:

![Fourteen accidents and what driftgate says about them](docs/demo.svg)

And this is a check of three files:

![Two broken files with cause, rows and repair](docs/check.svg)

## The contract

`driftgate learn` writes a YAML file for people and a Parquet file with a sample to compare with.
Both belong in git. This one was written by the first command above, nothing was typed by hand (shortened):

```yaml
name: orders
rows: {min: 260, max: 2100}
unique:
- [order_id]
columns:
  order_id: {type: text, empty: never, shapes: ['9']}
  shop: {type: text, empty: never, values: [DE, ES, FR, IT, NL, PL]}
  unit_price: {type: number, empty: never, min: 0, max: 2000}
  rating: {type: integer, empty: 0.91, min: 0, max: 20}
always:
- ABS(net - (quantity * unit_price)) < 0.0055
- ABS(total - (net + shipping)) < 0.0055
- ordered_at <= delivery
```

It finds the arithmetic between columns by itself. Change what you know better: `drift: 0.2` allows
a column to move more, `drift: off` leaves it alone, and `always` takes any SQL condition.

## More commands

| | |
|---|---|
| `driftgate repair bad.csv -o good.csv` | turns back everything that can be proven, exits with 1 if something is left |
| `driftgate compare old.csv new.csv` | the same questions for two files, without a contract |
| `driftgate learn all.parquet --by created_at --every day` | one file with many days, every day is a batch |

## How it works

```mermaid
flowchart LR
    good[good files] --> learn --> contract[(contract.yaml<br>sample.parquet)]
    new[new file] --> fit[names and types<br>renamed, comma, dates]
    contract --> fit --> measure[share of rows<br>that moved]
    measure --> where[where?<br>a value, a row, everywhere]
    where --> why[why?<br>try an idea, turn it back]
    why -->|as always again| cause[cause and repair]
    why -->|still strange| drift[drift, in numbers]
    cause --> rules[rules on the<br>repaired rows]
    drift --> rules --> report[text, JSON, HTML]
```

1. **One unit for all columns.** Every column is cut into buckets: ranges of numbers, names, shapes
   of texts (`N14228` is `A9`), hours of the day. The distance is the share of rows
   that would have to change their bucket. 19% means 19% of the rows, for prices and for countries.
2. **The limit comes from the files.** Every good file is compared with the other ones. The
   strangest of them sets the limit, with more room for small files, which differ by chance.
3. **Where.** One value of another column, up to three of them, or everything from one row on.
4. **Why.** Units, signs, time zones, encodings, lost zeros, renamed values, swapped columns,
   placeholders instead of empty cells, and some more. An idea that can be turned back is turned
   back and measured again. One that cannot, like rounding, is played with the good files.
5. **What is left.** The rules run on the repaired rows. What they still find is reported on its own.

A large file is explained from 40,000 of its rows and repaired as a whole: 985,524 rows with 15 columns
(122 MB of CSV) take about 9 seconds.

## Good to know

- With a single good file it cannot know how much files differ, so it is careful. Ten are fine, thirty are better.
- An accident that touches one or two rows is found by the rules at best. It does not move anything.
- What looks like an accident can be the truth. On 3 November 2013 all flights "are 1 hour later":
  the data is in UTC, and summer time had ended that night.

## Settings

From the environment or a `.env` file, see [.env.example](.env.example).

## Development

```bash
uv sync
uv run pytest -n auto
uv run ruff check . && uv run mypy
uv run --group bench python benchmarks/flights.py
```

112 tests. Every line of repair code that is printed in them is also run, and has to give the same
rows as the repair itself.

## Roadmap

- [x] Contracts from good files, with arithmetic between columns
- [x] Causes with proof, place and repair code
- [x] HTML report, JSON, annotations for GitHub
- [x] Many days in one file
- [ ] Read from Postgres and S3
- [ ] Accept an incident, so that the new normal is learned from it
- [ ] Causes that follow from two columns, such as a wrong exchange rate by currency

## License

[MIT](LICENSE)
