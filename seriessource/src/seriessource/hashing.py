"""Block hashes of values, and the value types checks name (doc/seriessource.md, section 6.1)."""

from __future__ import annotations

import hashlib
import re
import struct
from typing import Any

import numpy as np

BLOCK_ROWS = 65536
_SHA256 = re.compile(r"[0-9a-f]{64}")


def is_sha256(value: Any) -> bool:
    """Whether `value` is a SHA-256 digest as every form writes one: 64
    lower-case hex digits."""
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def type_name(dtype: np.dtype) -> str:
    """A value type without byte order: f4, i8, u1, b1 (boolean), str."""
    dtype = np.dtype(dtype)
    if dtype.kind == "b":
        return "b1"
    if dtype.kind in "fiu":
        return f"{dtype.kind}{dtype.itemsize}"
    if dtype.kind in "SUO":
        return "str"
    raise TypeError(f"no value type for {dtype}")


def hash_values(values: np.ndarray) -> str:
    """SHA-256 of values: numbers as little-endian bytes of their type,
    booleans as their bytes, strings UTF-8 each after its length as 4
    little-endian bytes (a fixed-length string's trailing NULs removed)."""
    digest = hashlib.sha256()
    values = np.asarray(values)
    if values.dtype.kind == "b":
        digest.update(np.ascontiguousarray(values).view(np.uint8).tobytes())
    elif values.dtype.kind in "fiu":
        little = values.dtype.newbyteorder("<")
        digest.update(np.ascontiguousarray(values, dtype=little).tobytes())
    else:
        for value in values.tolist():
            if isinstance(value, bytes):  # a fixed-length string
                value = value.rstrip(b"\x00").decode("utf-8")
            elif not isinstance(value, str):
                raise TypeError(f"cannot hash a {type(value).__name__} as a string")
            data = value.encode("utf-8")
            digest.update(struct.pack("<I", len(data)))
            digest.update(data)
    return digest.hexdigest()
