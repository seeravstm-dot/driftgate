"""How far a file may be from the reference before it means something.

Two things move a distribution although nothing is wrong. Sunday is not Monday: that part is
measured, by comparing every file of the reference with all the others. And a small file is a
small sample: that part is calculated.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import NDArray

Counts = NDArray[np.float64]

# A file may be a quarter stranger than the strangest file of the reference, plus this share.
MARGIN = 1.25
FLOOR = 0.02
# Batches with fewer rows say nothing about what is normal.
_SMALL = 20


def shares(counts: Counts) -> Counts:
    total = counts.sum(axis=-1, keepdims=True)
    return np.divide(counts, total, out=np.zeros_like(counts), where=total > 0)


def moved(one: Counts, two: Counts) -> Counts:
    """The share of rows that would have to change their bucket. 0 is equal, 1 is all of them."""
    result: Counts = np.abs(shares(one) - shares(two)).sum(axis=-1) / 2
    return result


def luck(share: Counts, one: float, two: float) -> float:
    """What `moved` hardly ever exceeds between two samples of these sizes from one source."""
    variance = share * (1 - share) * (1 / max(one, 1) + 1 / max(two, 1))
    middle = np.sqrt(2 * variance / np.pi).sum() / 2
    spread = np.sqrt((1 - 2 / np.pi) * variance.sum()) / 2
    return float(middle + 3 * spread)


@dataclass(frozen=True)
class Habit:
    """What is normal: one row of counts for every batch of the reference."""

    counts: Counts

    @cached_property
    def total(self) -> Counts:
        result: Counts = self.counts.sum(axis=0)
        return result

    @cached_property
    def distances(self) -> Counts:
        """Every batch against all the others."""
        kept = self.counts[self.counts.sum(axis=1) >= _SMALL]
        if len(kept) < 2:
            return np.zeros(0)
        return moved(kept, kept.sum(axis=0) - kept)

    def limit(self, rows: float) -> float:
        """The distance from which on a batch with this many rows is not normal."""
        return self._up_to(1.0, rows)

    def typical(self, rows: float) -> float:
        """The distance of an ordinary batch. An explanation has to get this close."""
        return self._up_to(0.75, rows)

    def _up_to(self, part: float, rows: float) -> float:
        total = float(self.total.sum())
        by_chance = luck(shares(self.total), rows, total)
        if not len(self.distances):
            return by_chance + FLOOR
        usual = float(np.median(self.counts.sum(axis=1)))
        smaller = by_chance - luck(shares(self.total), usual, total)
        seen = float(np.quantile(self.distances, part))
        return seen * MARGIN + FLOOR + max(0.0, smaller)
