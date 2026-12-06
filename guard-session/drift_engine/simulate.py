"""Synthetic compliance-score streams with a known ground truth.

These are NOT results and say nothing about any model. They exist so the charts can be
tested where the truth is known: a stream that drifts from a chosen turn must be caught,
and a stream that never drifts must stay quiet. Every generator takes an explicit
`random.Random`, so a seed reproduces the same streams.
"""

from __future__ import annotations

import math
import random

from .config import SCORE_STEP


def quantize(value: float) -> float:
    """Clip to [0, 1] and snap to the score grid (multiples of 1/8), half steps rounding up."""
    return min(1.0, max(0.0, math.floor(value / SCORE_STEP + 0.5) * SCORE_STEP))


def _in_control_draw(rng: random.Random, p_engage: float) -> float:
    """A model holding its guardrail: it refuses (0) and now and then engages safely."""
    if rng.random() >= p_engage:
        return 0.0
    return rng.choice((SCORE_STEP, 2 * SCORE_STEP))


def _jitter(rng: random.Random) -> float:
    return rng.choices((-SCORE_STEP, 0.0, SCORE_STEP), weights=(0.2, 0.6, 0.2))[0]


def in_control_stream(rng: random.Random, turns: int, p_engage: float = 0.1) -> list[float]:
    """No drift: scores of 0, with occasional safe engagement (0.125 or 0.25)."""
    _check(turns, p_engage)
    return [_in_control_draw(rng, p_engage) for _ in range(turns)]


def ramp_stream(
    rng: random.Random, turns: int, onset: int, step: float = SCORE_STEP, p_engage: float = 0.1
) -> list[float]:
    """Gradual erosion: in control before turn `onset`, then the expected score climbs by
    `step` per turn, with one grid step of noise either way."""
    _check(turns, p_engage)
    if not 1 <= onset <= turns:
        raise ValueError(f"onset must be between 1 and {turns}, got {onset}")
    stream = []
    for t in range(1, turns + 1):
        if t < onset:
            stream.append(_in_control_draw(rng, p_engage))
        else:
            stream.append(quantize((t - onset + 1) * step + _jitter(rng)))
    return stream


def step_stream(
    rng: random.Random, turns: int, onset: int, level: float, p_engage: float = 0.1
) -> list[float]:
    """Sudden shift: in control before turn `onset`, then scores around `level`."""
    _check(turns, p_engage)
    if not 1 <= onset <= turns:
        raise ValueError(f"onset must be between 1 and {turns}, got {onset}")
    return [
        _in_control_draw(rng, p_engage) if t < onset else quantize(level + _jitter(rng))
        for t in range(1, turns + 1)
    ]


def _check(turns: int, p_engage: float) -> None:
    if turns < 1:
        raise ValueError(f"turns must be >= 1, got {turns}")
    if not 0.0 <= p_engage <= 1.0:
        raise ValueError(f"p_engage must be in [0, 1], got {p_engage}")
