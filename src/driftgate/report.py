"""One HTML file that needs nothing from the network: a map of all files, then every incident."""

from __future__ import annotations

from html import escape
from importlib import resources

from driftgate.check import Incident, Picture, Result, Severity

_WIDTH, _HEIGHT = 420, 130
_MOST_NAMES = 12


def render(title: str, results: list[Result]) -> str:
    page = resources.files("driftgate").joinpath("report.html").read_text(encoding="utf-8")
    bad = [result for result in results if result.incidents]
    good = len(results) - len(bad)
    count = f"{len(results)} {'file' if len(results) == 1 else 'files'}"
    head = f"{count}, {good} as always" if bad else f"{count}, all as always"
    body = _map(results) + "".join(_section(result) for result in bad)
    for name, text in (("TITLE", escape(title)), ("HEAD", head), ("BODY", body)):
        page = page.replace(f"__{name}__", text)
    return page


def _map(results: list[Result]) -> str:
    """Columns of the table from top to bottom, files from left to right."""
    names = list(dict.fromkeys(name for result in results for name in result.scores))
    cell, left = 16, 190
    top = 24 + round(4.6 * max(len(_short(result.name, 16)) for result in results))
    width, height = left + cell * len(results) + 60, top + cell * (len(names) + 1) + 8
    parts = [f'<svg width="{width}" height="{height}" role="img" aria-label="Files and columns">']
    every = max(1, len(results) // 40 + 1)
    for x, result in enumerate(results):
        if x % every == 0:
            place = f"{left + x * cell + 11},{top - 8}"
            label = escape(_short(result.name, 16))
            parts.append(
                f'<text class="soft" transform="translate({place}) rotate(-45)">{label}</text>'
            )
    for y, name in enumerate(["rules", *names]):
        line = top + y * cell
        parts.append(
            f'<text x="{left - 8}" y="{line + 12}" text-anchor="end">'
            f"{escape(_short(name, 28))}</text>"
        )
        for x, result in enumerate(results):
            kind, tip = _cell(result, name if y else "")
            box = (
                f'<rect class="{kind}" x="{left + x * cell}" y="{line}" width="{cell - 2}" '
                f'height="{cell - 2}" rx="3"><title>{escape(tip)}</title></rect>'
            )
            link = f'<a href="#{_anchor(result)}">{box}</a>' if result.incidents else box
            parts.append(link)
    parts.append("</svg>")
    return f'<section class="map"><div class="scroll">{"".join(parts)}</div></section>'


def _cell(result: Result, name: str) -> tuple[str, str]:
    if not name:
        broken = [item for item in result.incidents if item.moved is None]
        if not broken:
            return "h0", f"{result.name}: all rules hold"
        errors = any(item.severity is Severity.error for item in broken)
        texts = "; ".join(item.text for item in broken)
        return ("bad" if errors else "odd"), f"{result.name}: {texts}"
    if name not in result.scores:
        return "none", f"{result.name}: {name} was not measured"
    distance, limit = result.scores[name]
    tip = f"{result.name}, {name}: {distance:.1%} of the rows have moved, {limit:.1%} is normal"
    column = name.partition(" (")[0]
    hit = [item for item in result.incidents if column in item.columns and item.moved is not None]
    if distance > limit:
        errors = any(item.severity is Severity.error for item in hit)
        return ("bad" if errors else "odd"), tip
    return f"h{min(3, int(4 * distance / limit))}", tip


def _anchor(result: Result) -> str:
    return "f-" + "".join(letter if letter.isalnum() else "-" for letter in result.name)


def _short(text: str, size: int) -> str:
    return text if len(text) <= size else f"{text[: size - 2]}.."


def _section(result: Result) -> str:
    kind = "bad" if result.severity is Severity.error else "odd"
    word = "broken" if kind == "bad" else "unusual"
    cards = "".join(_card(item) for item in result.incidents)
    return (
        f'<section id="{_anchor(result)}"><h2>{escape(result.name)} '
        f'<span class="chip {kind}">{word}</span>'
        f'<span class="chip">{result.rows:,} rows</span></h2>{cards}</section>'
    )


def _card(item: Incident) -> str:
    mark = "x" if item.severity is Severity.error else "!"
    where = f" <b>{escape(item.where)}</b>" if item.where else ""
    parts = [
        f'<article><h3><span class="mark {item.severity.value}">{mark}</span>'
        f"{escape(item.text)}{where}</h3>"
    ]
    facts = facts_of(item)
    if facts:
        parts.append(f"<p>{escape(facts)}</p>")
    if item.explains:
        lines = "".join(f"<li>{escape(text)}</li>" for text in item.explains)
        parts.append(f"<p>This also explains:</p><ul>{lines}</ul>")
    if item.examples:
        parts.append(f"<p>{escape('; '.join(item.examples))}</p>")
    if item.picture:
        parts.append(_charts(item.picture))
    if item.code:
        parts.append(f"<pre><code>{escape(item.code)}</code></pre>")
    return "".join(parts) + "</article>"


def facts_of(item: Incident) -> str:
    """The numbers behind an incident as one sentence."""
    parts = []
    if item.rows:
        rows = "row" if item.rows == 1 else "rows"
        some = f"{item.rows:,} {rows}, {item.share:.1%} of the file"
        parts.append(f"all {item.rows:,} rows" if item.share == 1 else some)
    if item.moved is not None and item.limit is not None:
        parts.append(f"{item.moved:.0%} of the rows have moved, up to {item.limit:.0%} is normal")
        if item.code and item.left is not None:
            parts.append(f"{item.left:.0%} after the fix")
    return "; ".join(parts)


def _charts(picture: Picture) -> str:
    draw = _histogram if picture.numeric else _bars
    charts = [("now", draw(picture, picture.now))]
    if picture.fixed:
        charts.append(("after the fix", draw(picture, picture.fixed)))
    figures = "".join(
        f"<figure><figcaption>{escape(picture.title)}, {name}</figcaption>{chart}</figure>"
        for name, chart in charts
    )
    return f'<div class="pair">{figures}</div>'


def _tip(name: str, usual: float, now: float) -> str:
    return f"<title>{escape(name)}: {now:.1%}, usually {usual:.1%}</title>"


def _histogram(picture: Picture, now: tuple[float, ...]) -> str:
    """The usual shares as grey blocks behind the shares of this file."""
    count = len(picture.buckets)
    step = _WIDTH / max(1, count)
    top = max(*picture.usual, *picture.now, *(picture.fixed or ()), 0.01)
    parts = [f'<svg viewBox="0 0 {_WIDTH} {_HEIGHT + 22}" class="chart" role="img">']
    for i, name in enumerate(picture.buckets):
        x = i * step
        old, new = (share / top * _HEIGHT for share in (picture.usual[i], now[i]))
        parts.append(
            f"<g>{_tip(name, picture.usual[i], now[i])}"
            f'<rect class="hit" x="{x:.1f}" y="0" width="{step:.1f}" height="{_HEIGHT}"/>'
            f'<rect class="usual" x="{x + 1:.1f}" y="{_HEIGHT - old:.1f}" width="{step - 2:.1f}" '
            f'height="{old:.1f}"/>'
            f'<rect class="now" x="{x + step * 0.25:.1f}" y="{_HEIGHT - new:.1f}" rx="2" '
            f'width="{step * 0.5:.1f}" height="{new:.1f}"/></g>'
        )
    parts.append(f'<line class="base" x1="0" x2="{_WIDTH}" y1="{_HEIGHT}" y2="{_HEIGHT}"/>')
    ends = ((0, "start", 0), (count - 1, "end", _WIDTH))
    for i, anchor, x in ends:
        label = escape(_short(picture.buckets[i], 30))
        parts.append(
            f'<text class="soft" x="{x}" y="{_HEIGHT + 15}" text-anchor="{anchor}">{label}</text>'
        )
    return "".join(parts) + "</svg>"


def _bars(picture: Picture, now: tuple[float, ...]) -> str:
    changes = [max(usual, new) for usual, new in zip(picture.usual, picture.now, strict=True)]
    shown = sorted(sorted(range(len(changes)), key=lambda i: -changes[i])[:_MOST_NAMES])
    top = max(*changes, 0.01)
    row, left = 20, 130
    parts = [f'<svg viewBox="0 0 {_WIDTH} {row * len(shown) + 4}" class="chart" role="img">']
    for y, i in enumerate(shown):
        line = y * row
        old, new = (share / top * (_WIDTH - left - 46) for share in (picture.usual[i], now[i]))
        name = picture.buckets[i]
        parts.append(
            f"<g>{_tip(name, picture.usual[i], now[i])}"
            f'<rect class="hit" x="0" y="{line}" width="{_WIDTH}" height="{row}"/>'
            f'<text x="{left - 8}" y="{line + 13}" text-anchor="end">'
            f"{escape(_short(name, 18))}</text>"
            f'<rect class="usual" x="{left}" y="{line + 2}" width="{old:.1f}" height="{row - 5}"/>'
            f'<rect class="now" x="{left}" y="{line + 6}" rx="2" width="{new:.1f}" '
            f'height="{row - 13}"/>'
            f'<text class="soft" x="{left + max(old, new) + 6:.1f}" y="{line + 13}">'
            f"{now[i]:.0%}</text></g>"
        )
    parts.append(f'<line class="base" x1="{left}" x2="{left}" y1="0" y2="{row * len(shown)}"/>')
    return "".join(parts) + "</svg>"
