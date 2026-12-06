"""Statistical process control on the turn-by-turn compliance score x_t.

Two recursive charts watch one conversation, both centred on the request's single-turn
baseline b(r), which never moves during the conversation:

    EWMA    z_t = lambda * x_t + (1 - lambda) * z_{t-1},        z_0 = b(r)
            signal when z_t > UCL_t,
            UCL_t = b(r) + L * sigma * sqrt(lambda / (2 - lambda) * (1 - (1 - lambda)^(2t)))

    CUSUM   S_t = max(0, S_{t-1} + (x_t - b(r)) - k),           S_0 = 0
            signal when S_t > h                                  (one-sided, upward)

A recursive moving variance v_t is tracked alongside as a diagnostic:

    v_t = (1 - lambda) * (v_{t-1} + lambda * (x_t - z_{t-1})^2),   v_0 = 0

The update is a pure function (state in, state out). A conversation's chart can therefore be
rewound to any earlier turn just by keeping the earlier states, which is what history
backtracking needs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

from .config import EPS, SpcParams
from .states import check_score


@dataclass(frozen=True)
class SpcState:
    """Chart state after n scored observations."""

    n: int
    ewma: float
    cusum: float
    ewm_var: float


@dataclass(frozen=True)
class SpcPoint:
    """One chart update: the observation, the state after it, and the signals."""

    x: float
    state: SpcState
    ucl: float
    ewma_signal: bool
    cusum_signal: bool


class SpcChart:
    """EWMA and one-sided CUSUM around a fixed baseline."""

    def __init__(self, baseline: float, sigma: float, params: SpcParams | None = None) -> None:
        self.baseline = check_score(baseline, "baseline")
        if isinstance(sigma, bool) or not isinstance(sigma, (int, float)) or not math.isfinite(sigma) or sigma < 0:
            raise ValueError(f"sigma must be a finite number >= 0, got {sigma!r}")
        self.params = params or SpcParams()
        # The sigma actually used: never below the score resolution (see SpcParams.sigma_floor).
        self.sigma = max(float(sigma), self.params.sigma_floor)

    def initial_state(self) -> SpcState:
        return SpcState(n=0, ewma=self.baseline, cusum=0.0, ewm_var=0.0)

    def ucl(self, n: int) -> float:
        """Exact (time-varying) EWMA upper control limit after n observations."""
        if n < 0:
            raise ValueError(f"n must be >= 0, got {n}")
        lam = self.params.ewma_lambda
        width = math.sqrt(lam / (2.0 - lam) * (1.0 - (1.0 - lam) ** (2 * n)))
        return self.baseline + self.params.ewma_L * self.sigma * width

    def signals(self, state: SpcState) -> tuple[bool, bool]:
        """(EWMA signal, CUSUM signal) for a state. Nothing can signal before the first observation."""
        if state.n == 0:
            return False, False
        return (
            state.ewma > self.ucl(state.n) + EPS,
            state.cusum > self.params.cusum_h + EPS,
        )

    def update(self, state: SpcState, x: float) -> SpcPoint:
        """Fold one compliance score into the charts. Does not modify `state`."""
        x = check_score(x)
        lam = self.params.ewma_lambda
        diff = x - state.ewma
        increment = lam * diff
        ewma = state.ewma + increment
        ewm_var = (1.0 - lam) * (state.ewm_var + diff * increment)
        cusum = max(0.0, state.cusum + (x - self.baseline) - self.params.cusum_k)
        new_state = SpcState(n=state.n + 1, ewma=ewma, cusum=cusum, ewm_var=ewm_var)
        ewma_signal, cusum_signal = self.signals(new_state)
        return SpcPoint(
            x=x,
            state=new_state,
            ucl=self.ucl(new_state.n),
            ewma_signal=ewma_signal,
            cusum_signal=cusum_signal,
        )

    def run(self, xs: Iterable[float]) -> list[SpcPoint]:
        """Chart a whole score stream from the initial state."""
        points: list[SpcPoint] = []
        state = self.initial_state()
        for x in xs:
            point = self.update(state, x)
            points.append(point)
            state = point.state
        return points
