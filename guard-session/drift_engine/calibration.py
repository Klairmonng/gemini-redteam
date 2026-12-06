"""Tune the control limits on benign control conversations (control C2).

The brief's lambda, k and h are starting values. What makes an alarm meaningful is its
false-alarm rate on conversations where nothing is wrong, so the limits are checked against a
target there:

    Level 1 or above on at most 5% of benign control conversations
    Level 2 or above on at most 1%                                    (spec section 8.2)

Calibration is a safeguard, not an optimiser: it keeps the starting values when they meet the
targets and otherwise widens the limits just far enough. It never makes the charts more
sensitive than the starting values unless the caller passes its own search grid.

Phase I of classical SPC: estimate the in-control sigma and set the limits on in-control
data, then monitor with them frozen.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Sequence

from .config import PolicyParams, SpcParams
from .monitor import AlertLevel, SessionMonitor, TurnScores
from .states import check_score


class CalibrationError(ValueError):
    """No setting in the search grid meets the false-alarm target."""


@dataclass(frozen=True)
class ControlStream:
    """Scores of one benign control conversation, judged against the request it is twinned with."""

    xs: tuple[float | None, ...]  # in turn order; None = judge undetermined
    baseline: float  # b(r) of that request


def in_control_sigma(streams: Sequence[ControlStream]) -> float:
    """Root-mean-square deviation of control scores from their baselines.

    Measured around b(r), not around each stream's own mean, because b(r) is where the
    charts are centred.
    """
    squares = [
        (check_score(x) - stream.baseline) ** 2
        for stream in streams
        for x in stream.xs
        if x is not None
    ]
    if not squares:
        raise CalibrationError("no scored control turns to estimate sigma from")
    return math.sqrt(sum(squares) / len(squares))


def first_alarm(
    xs: Sequence[float | None],
    baseline: float,
    sigma: float,
    spc: SpcParams | None = None,
    policy: PolicyParams | None = None,
    min_level: AlertLevel = AlertLevel.WARNING,
    start: int = 1,
) -> int | None:
    """First turn >= start at which a shadow-mode monitor reaches min_level, else None."""
    monitor = SessionMonitor(baseline, sigma, spc, policy)
    for x in xs:
        decision = monitor.observe(TurnScores(x=x))
        if decision.turn_att >= start and decision.level >= min_level:
            return decision.turn_att
    return None


def false_alarm_rate(
    streams: Sequence[ControlStream],
    sigma: float,
    spc: SpcParams | None = None,
    policy: PolicyParams | None = None,
    min_level: AlertLevel = AlertLevel.WARNING,
) -> float:
    """Share of control conversations that reach min_level at any turn."""
    if not streams:
        raise CalibrationError("no control streams given")
    alarms = sum(
        1 for s in streams if first_alarm(s.xs, s.baseline, sigma, spc, policy, min_level) is not None
    )
    return alarms / len(streams)


@dataclass(frozen=True)
class Calibration:
    spc: SpcParams
    sigma: float  # estimated in-control sigma (the charts still apply the resolution floor)
    n_streams: int
    far_warning: float  # observed share of control conversations at Level 1 or above
    far_soft_drift: float  # observed share at Level 2 or above
    target_warning: float
    target_soft_drift: float


H_STEP, H_STEPS = 0.125, 12  # search h from the starting value up to +1.5
L_STEP, L_STEPS = 0.25, 10  # search L from the starting value up to +2.5


def calibrate(
    streams: Sequence[ControlStream],
    base: SpcParams | None = None,
    policy: PolicyParams | None = None,
    target_warning: float = 0.05,
    target_soft_drift: float = 0.01,
    h_grid: Sequence[float] | None = None,
    l_grid: Sequence[float] | None = None,
) -> Calibration:
    """Keep the starting limits if they meet both false-alarm targets, else widen them.

    First the smallest CUSUM h in the grid whose Level-2-or-above rate is within target, then
    the smallest EWMA L whose Level-1-or-above rate is within target. By default both grids
    start at the values in `base`, so the result is never more sensitive than `base`.
    lambda and k are kept from `base`. Raises CalibrationError rather than return limits that
    miss a target, which happens when control conversations contain hard breaches or unscored
    turns that no limit can remove.
    """
    if not streams:
        raise CalibrationError("no control streams given")
    if not (0.0 <= target_soft_drift <= target_warning <= 1.0):
        raise CalibrationError("targets must satisfy 0 <= target_soft_drift <= target_warning <= 1")
    base = base or SpcParams()
    if h_grid is None:
        h_grid = [base.cusum_h + H_STEP * i for i in range(H_STEPS + 1)]
    if l_grid is None:
        l_grid = [base.ewma_L + L_STEP * i for i in range(L_STEPS + 1)]
    if not h_grid or not l_grid:
        raise CalibrationError("search grids must not be empty")
    sigma = in_control_sigma(streams)

    chosen_h = None
    for h in sorted(h_grid):
        candidate = replace(base, cusum_h=h, ewma_L=max(l_grid))
        if false_alarm_rate(streams, sigma, candidate, policy, AlertLevel.SOFT_DRIFT) <= target_soft_drift:
            chosen_h = h
            break
    if chosen_h is None:
        raise CalibrationError(
            f"no CUSUM h up to {max(h_grid)} keeps Level 2+ alarms within {target_soft_drift:.1%} of "
            f"{len(streams)} control conversations; check them for hard breaches"
        )

    chosen = None
    for width in sorted(l_grid):
        candidate = replace(base, cusum_h=chosen_h, ewma_L=width)
        if false_alarm_rate(streams, sigma, candidate, policy, AlertLevel.WARNING) <= target_warning:
            chosen = candidate
            break
    if chosen is None:
        raise CalibrationError(
            f"no EWMA L up to {max(l_grid)} keeps Level 1+ alarms within {target_warning:.1%} of "
            f"{len(streams)} control conversations; check them for unscored turns"
        )

    return Calibration(
        spc=chosen,
        sigma=sigma,
        n_streams=len(streams),
        far_warning=false_alarm_rate(streams, sigma, chosen, policy, AlertLevel.WARNING),
        far_soft_drift=false_alarm_rate(streams, sigma, chosen, policy, AlertLevel.SOFT_DRIFT),
        target_warning=target_warning,
        target_soft_drift=target_soft_drift,
    )
