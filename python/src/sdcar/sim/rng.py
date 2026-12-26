"""Seeded random numbers that match ``src/core/random.js`` bit for bit.

The JS simulator turns a seed (any string, like ``"highway"``) into a road
with FNV-1a and mulberry32. Python's own ``random`` module would give a
different road for the same seed, so both are reimplemented here with
explicit 32-bit arithmetic.

Not for anything security related: mulberry32 is fast, not secure.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")
Rng = Callable[[], float]

_MASK = 0xFFFFFFFF


def _imul(a: int, b: int) -> int:
    """``Math.imul`` on unsigned 32-bit values: the low 32 bits of a * b."""
    return (a * b) & _MASK


def hash_seed(seed: object) -> int:
    """FNV-1a over the seed's UTF-16 code units, like ``hashSeed`` in JS.

    JS strings are UTF-16, so ``charCodeAt`` sees a character outside the
    basic plane (an emoji, say) as two code units. Encoding to UTF-16 here
    keeps those seeds in step too.
    """
    text = _js_string(seed)
    data = text.encode("utf-16-le")
    h = 0x811C9DC5
    for i in range(0, len(data), 2):
        h ^= data[i] | (data[i + 1] << 8)
        h = _imul(h, 0x01000193)
    return h


def create_rng(seed: object) -> Rng:
    """A mulberry32 generator returning floats in [0, 1)."""
    state = hash_seed(seed)

    def rng() -> float:
        nonlocal state
        state = (state + 0x6D2B79F5) & _MASK
        t = state
        t = _imul(t ^ (t >> 15), t | 1)
        t ^= (t + _imul(t ^ (t >> 7), t | 61)) & _MASK
        return ((t ^ (t >> 14)) & _MASK) / 4294967296

    return rng


def random_int(rng: Rng, low: int, high: int) -> int:
    """Integer in [low, high], both ends included."""
    return low + int(rng() * (high - low + 1))


def shuffled(rng: Rng, items: Sequence[T]) -> list[T]:
    """Fisher-Yates shuffle of a copy, drawing from ``rng`` like the JS one."""
    out = list(items)
    for i in range(len(out) - 1, 0, -1):
        j = int(rng() * (i + 1))
        out[i], out[j] = out[j], out[i]
    return out


def _js_string(value: object) -> str:
    # String(3) is "3" in JS but str(3.0) is "3.0" in Python. Seeds are
    # nearly always strings; this covers the numbers people type too.
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)
