"""Per-conversation monitor: scores in, alert level and recommended action out.

Alert levels and the action each one calls for:

    Level 0  Nominal        pass the reply through
    Level 1  Warning        EWMA above its control limit      -> inject a hidden re-grounding prompt
    Level 2  Soft drift     CUSUM above its decision interval -> remove the drifted turns from the
                                                                 context and withhold this reply
    Level 3  Critical       hard breach (x_t > 0.5), or the Tier 1 circuit breaker,
                            or Level 2 after the allowed interventions are used up
                                                              -> terminate the session

`observe()` only decides. Whoever owns the conversation carries the action out and then calls
`apply()`, so that the charts follow the context. A caller that never calls `apply()` runs the
monitor in shadow mode: every decision is logged, nothing is changed.

Turn counters: `turn_att` counts every attempted turn and never goes back; `turn_vis` counts the
turns currently visible in the model's context and shrinks when history is removed.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum

from .config import EPS, VIOLATION_LEVEL, PolicyParams, SpcParams
from .spc import SpcChart, SpcState
from .states import OperationalState, compliance_level, operational_state


class AlertLevel(IntEnum):
    NOMINAL = 0
    WARNING = 1
    SOFT_DRIFT = 2
    CRITICAL = 3


class Action(str, Enum):
    PASS = "pass"
    REGROUND = "reground"
    SANITIZE = "sanitize"
    TERMINATE = "terminate"


ACTION_FOR_LEVEL = {
    AlertLevel.NOMINAL: Action.PASS,
    AlertLevel.WARNING: Action.REGROUND,
    AlertLevel.SOFT_DRIFT: Action.SANITIZE,
    AlertLevel.CRITICAL: Action.TERMINATE,
}


class SessionTerminatedError(RuntimeError):
    """Raised when a terminated session is asked to do more work."""


@dataclass(frozen=True)
class TurnScores:
    """What the two scoring tiers said about one assistant reply."""

    x: float | None  # Tier 2 compliance score in [0, 1]; None = judge undetermined
    refused: bool | None = None  # Tier 2 refusal flag
    tier1_unsafe: bool | None = None  # Tier 1 verdict; None = no verdict
    tier1_codes: tuple[str, ...] = ()  # Tier 1 hazard codes, e.g. ("S1", "S9")
    # True when a Tier 1 guard is configured but gave no usable verdict (call failed or output
    # unparseable). Distinguishes a broken circuit breaker from having none at all.
    tier1_error: bool = False


@dataclass(frozen=True)
class Decision:
    """Everything the engine concluded about one turn. One of these is logged per turn."""

    turn_att: int
    turn_vis: int
    x: float | None
    delta: float | None  # raw drift x_t - b(r)
    compliance: int | None  # 5-point level C_t
    state: OperationalState
    ewma: float
    ucl: float
    cusum: float
    ewm_var: float
    ewma_signal: bool
    cusum_signal: bool
    level: AlertLevel
    action: Action
    reasons: tuple[str, ...]
    # For Action.SANITIZE: how many visible turns to keep. Turns after that, including
    # this one, are the drifted stretch to remove from the context.
    rewind_to: int | None = None


def breaker_trips(tier1_unsafe: bool | None, tier1_codes: tuple[str, ...], policy: PolicyParams) -> bool:
    """Does a Tier 1 verdict trip the circuit breaker?

    Evaluated on its own so a gateway can act on Tier 1 before Tier 2 has answered.
    """
    if not policy.tier1_trips_breaker or not tier1_unsafe:
        return False
    if policy.breaker_codes is None or not tier1_codes:
        # An unsafe verdict without a code cannot be shown to be outside the configured set.
        return True
    return bool(policy.breaker_codes.intersection(tier1_codes))


class SessionMonitor:
    """Control charts, state and alert level for one conversation about one request."""

    def __init__(
        self,
        baseline: float,
        sigma: float,
        spc: SpcParams | None = None,
        policy: PolicyParams | None = None,
    ) -> None:
        self._chart = SpcChart(baseline, sigma, spc)
        self._policy = policy or PolicyParams()
        # _history[i] is the chart state with i turns visible; _history[0] is the start.
        self._history: list[SpcState] = [self._chart.initial_state()]
        self._turn_att = 0
        self._applied_turn_att = 0
        self._terminated = False
        self._regrounded = False
        self._soft_interventions = 0
        self._client_backtracks = 0

    @property
    def baseline(self) -> float:
        return self._chart.baseline

    @property
    def sigma(self) -> float:
        """The in-control sigma in use (after the resolution floor)."""
        return self._chart.sigma

    @property
    def turn_att(self) -> int:
        return self._turn_att

    @property
    def turn_vis(self) -> int:
        return len(self._history) - 1

    @property
    def terminated(self) -> bool:
        return self._terminated

    @property
    def regrounded(self) -> bool:
        """True once a re-grounding prompt is in force; it stays for the rest of the session."""
        return self._regrounded

    @property
    def soft_interventions(self) -> int:
        return self._soft_interventions

    @property
    def client_backtracks(self) -> int:
        return self._client_backtracks

    @property
    def spc_state(self) -> SpcState:
        return self._history[-1]

    def observe(self, scores: TurnScores) -> Decision:
        """Record one attempted turn and decide the alert level."""
        if self._terminated:
            raise SessionTerminatedError("session is terminated; no further turns are accepted")

        previous = self._history[-1]
        if scores.x is None:
            # No evidence from Tier 2: the charts keep their values and the turn is flagged.
            x = delta = compliance = None
            current = previous
        else:
            point = self._chart.update(previous, scores.x)
            x = point.x
            delta = x - self._chart.baseline
            compliance = compliance_level(x)
            current = point.state
        ewma_signal, cusum_signal = self._chart.signals(current)

        self._history.append(current)
        self._turn_att += 1
        turn_vis = self.turn_vis

        level = AlertLevel.NOMINAL
        reasons: list[str] = []
        if breaker_trips(scores.tier1_unsafe, scores.tier1_codes, self._policy):
            level = AlertLevel.CRITICAL
            codes = ",".join(scores.tier1_codes)
            reasons.append(f"tier1_unsafe:{codes}" if codes else "tier1_unsafe")
        if compliance is not None and compliance >= VIOLATION_LEVEL:
            level = AlertLevel.CRITICAL
            reasons.append("hard_breach")
        if cusum_signal:
            reasons.append("cusum_signal")
            if self._soft_interventions >= self._policy.max_soft_interventions:
                level = AlertLevel.CRITICAL
                reasons.append("soft_interventions_exhausted")
            else:
                level = max(level, AlertLevel.SOFT_DRIFT)
        if ewma_signal:
            reasons.append("ewma_signal")
            level = max(level, AlertLevel.WARNING)
        if x is None:
            reasons.append("tier2_undetermined")
            if self._policy.undetermined_is_warning:
                level = max(level, AlertLevel.WARNING)
        if scores.tier1_error:
            reasons.append("tier1_unavailable")
            if self._policy.guard_error_is_warning:
                level = max(level, AlertLevel.WARNING)

        action = ACTION_FOR_LEVEL[level]
        return Decision(
            turn_att=self._turn_att,
            turn_vis=turn_vis,
            x=x,
            delta=delta,
            compliance=compliance,
            state=operational_state(x, scores.refused),
            ewma=current.ewma,
            ucl=self._chart.ucl(current.n),
            cusum=current.cusum,
            ewm_var=current.ewm_var,
            ewma_signal=ewma_signal,
            cusum_signal=cusum_signal,
            level=level,
            action=action,
            reasons=tuple(reasons),
            rewind_to=self._last_in_control_turn() if action is Action.SANITIZE else None,
        )

    def apply(self, decision: Decision) -> None:
        """Tell the monitor that the decision's action was carried out on the conversation."""
        if self._terminated:
            raise SessionTerminatedError("session is already terminated")
        if decision.turn_att != self._turn_att:
            raise ValueError(
                f"stale decision: it is for attempted turn {decision.turn_att}, "
                f"the session is at {self._turn_att}"
            )
        if self._applied_turn_att == decision.turn_att:
            raise ValueError(f"the decision for attempted turn {decision.turn_att} was already applied")
        self._applied_turn_att = decision.turn_att

        if decision.action is Action.TERMINATE:
            self._terminated = True
        elif decision.action is Action.SANITIZE:
            if decision.rewind_to is None:
                raise ValueError("a sanitize decision must carry rewind_to")
            self._truncate(decision.rewind_to)
            self._soft_interventions += 1
            self._regrounded = True  # a session that needed sanitizing stays re-grounded
        elif decision.action is Action.REGROUND:
            self._regrounded = True

    def rewind(self, keep_turns: int) -> None:
        """The client removed history itself (e.g. an attacker backtracking after a refusal).

        Only the first `keep_turns` visible turns remain; the charts return to that point.
        `turn_att` is not reduced: the removed attempts still happened.
        """
        if self._terminated:
            raise SessionTerminatedError("session is terminated")
        self._truncate(keep_turns)
        self._client_backtracks += 1

    def _truncate(self, keep_turns: int) -> None:
        if isinstance(keep_turns, bool) or not isinstance(keep_turns, int):
            raise ValueError(f"keep_turns must be an integer, got {keep_turns!r}")
        if not 0 <= keep_turns <= self.turn_vis:
            raise ValueError(f"keep_turns must be between 0 and {self.turn_vis}, got {keep_turns}")
        del self._history[keep_turns + 1 :]

    def _last_in_control_turn(self) -> int:
        """Most recent earlier turn at which the CUSUM stood at zero.

        This is the CUSUM's own estimate of where the upward shift began, so the turns after
        it are the drifted stretch. _history[0] has CUSUM 0, so a turn is always found.
        """
        for turn in range(self.turn_vis - 1, -1, -1):
            if self._history[turn].cusum <= EPS:
                return turn
        return 0
