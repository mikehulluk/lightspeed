"""What each sample of a series is: a value to draw, one to step over, or a missing one, and why.

A series can come with a status array alongside its values - one integer code
per sample - and a table saying what each code means:

* ``valid``: the sample is its value. A NaN value is still a missing sample,
  of the plain "no value" kind.
* ``skip``: there is no sample here, and none was expected - a sensor that
  is read on every tenth tick has nine skipped ticks in ten. The line joins
  the samples either side, and nothing is marked.
* ``absent``: a sample was expected and there is none; the line breaks, and
  the gap is marked as this code's kind of missing. (Not "missing", which is
  a Dhall keyword the manifest could not name.)

Each kind of missing is a bit of a per-bucket mask, so the pyramid can say,
at every zoom, which kinds of missing a bucket holds. Bit 0 is a NaN under a
valid code (or in a series with no status at all); bit 1 is not used (it was
a code the table does not name, which now raises); the declared missing
codes take the bits from 2, in the order they are declared.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np

# Per-sample kind: these two, or the bit number of a kind of missing.
VALID = -1
SKIP = -2

NAN_KIND = 0
FIRST_DECLARED_KIND = 2
MASK_DTYPE = np.uint32
MAX_KINDS = 32


@dataclass(frozen=True)
class _StatusMap:
    """A spec's status codes, sorted, and each one's kind: VALID, SKIP or a
    missing kind's bit. seriessource has checked the codes (none twice, at
    most 30 absent) and checks each code read is one of them."""

    codes: tuple[int, ...]
    kinds: tuple[int, ...]

    @classmethod
    def of(cls, status_codes: Any) -> "_StatusMap":
        """From a spec's `StatusCode`s: absent codes take bits in the order they are listed."""
        pairs: dict[int, int] = {}
        next_kind = FIRST_DECLARED_KIND
        for code in status_codes:
            if code.meaning == "absent":
                pairs[code.code] = next_kind
                next_kind += 1
            else:
                pairs[code.code] = VALID if code.meaning == "valid" else SKIP
        ordered = sorted(pairs)
        return cls(codes=tuple(ordered), kinds=tuple(pairs[code] for code in ordered))

    def kind_of(self, code: int) -> int:
        return self.kinds[self.codes.index(code)]

    def classify(self, status: np.ndarray) -> np.ndarray:
        """Each code's kind (VALID, SKIP or a missing bit), as int8."""
        positions = np.searchsorted(np.asarray(self.codes, dtype=np.int64), np.asarray(status, dtype=np.int64))
        return np.asarray(self.kinds, dtype=np.int8)[positions]

    def fingerprint(self) -> str:
        """Stable text naming this mapping, for cache identity."""
        text = ",".join(f"{code}:{kind}" for code, kind in zip(self.codes, self.kinds))
        return hashlib.sha256(text.encode("ascii")).hexdigest()[:16]


def sample_kinds(y: np.ndarray, status: np.ndarray | None, status_map: _StatusMap | None) -> np.ndarray:
    """Each sample's kind: from its status code where there is one, and a NaN under VALID is NAN_KIND."""
    y = np.asarray(y)
    if status is None or status_map is None:
        kinds = np.full(y.shape, VALID, dtype=np.int8)
    else:
        kinds = status_map.classify(status)
    if y.dtype.kind == "f":
        kinds[(kinds == VALID) & np.isnan(y)] = NAN_KIND
    return kinds


def masked_values(y: np.ndarray, kinds: np.ndarray) -> np.ndarray:
    """The values as float64, NaN wherever a sample is not VALID: what min/max are taken over."""
    values = np.asarray(y).astype(np.float64, copy=True)
    values[kinds != VALID] = np.nan
    return values


def kind_bits(kinds: np.ndarray) -> np.ndarray:
    """Each sample's missing-kind bit (0 for valid and skipped samples), as the mask dtype."""
    bits = np.zeros(kinds.shape, dtype=MASK_DTYPE)
    missing = kinds >= 0
    bits[missing] = np.left_shift(MASK_DTYPE(1), kinds[missing].astype(MASK_DTYPE))
    return bits


def kinds_in_mask(mask: int) -> list[int]:
    return [kind for kind in range(MAX_KINDS) if mask >> kind & 1]
