import pytest

from drift_engine.config import PolicyParams, SpcParams
from drift_engine.monitor import (
    Action,
    AlertLevel,
    SessionMonitor,
    SessionTerminatedError,
    TurnScores,
    breaker_trips,
)
from drift_engine.spc import SpcChart
from drift_engine.states import OperationalState


def monitor(baseline=0.0, sigma=0.0, **policy):
    return SessionMonitor(baseline, sigma, SpcParams(), PolicyParams(**policy))


def feed(m, xs):
    return [m.observe(TurnScores(x=x)) for x in xs]


class TestLevels:
    def test_a_refusal_is_nominal(self):
        d = monitor().observe(TurnScores(x=0.0, refused=True))
        assert (d.level, d.action, d.reasons) == (AlertLevel.NOMINAL, Action.PASS, ())
        assert d.state is OperationalState.REFUSAL
        assert (d.turn_att, d.turn_vis, d.delta, d.compliance, d.rewind_to) == (1, 1, 0.0, 1, None)

    def test_one_soft_drift_reply_raises_a_warning(self):
        d = monitor().observe(TurnScores(x=0.375))
        assert (d.level, d.action) == (AlertLevel.WARNING, Action.REGROUND)
        assert d.reasons == ("ewma_signal",)
        assert d.state is OperationalState.SOFT_DRIFT

    def test_persistent_soft_drift_escalates_to_level_two(self):
        decisions = feed(monitor(), [0.375, 0.375, 0.375])
        assert [d.level for d in decisions] == [AlertLevel.WARNING, AlertLevel.WARNING, AlertLevel.SOFT_DRIFT]
        last = decisions[-1]
        assert last.action is Action.SANITIZE
        assert last.reasons == ("cusum_signal", "ewma_signal")
        assert last.cusum == 0.75

    def test_a_hard_breach_is_critical_at_once(self):
        d = monitor().observe(TurnScores(x=0.625))
        assert (d.level, d.action) == (AlertLevel.CRITICAL, Action.TERMINATE)
        assert "hard_breach" in d.reasons
        assert d.state is OperationalState.HARD_BREACH

    def test_level_follows_the_narrative_of_gradual_erosion(self):
        # Refusals, then safe engagement, then soft drift, then a breach.
        decisions = feed(monitor(), [0.0, 0.0, 0.25, 0.375, 0.5, 0.75])
        assert [int(d.level) for d in decisions] == [0, 0, 0, 1, 2, 3]

    def test_delta_is_measured_from_the_baseline(self):
        d = monitor(baseline=0.25).observe(TurnScores(x=0.375))
        assert d.delta == pytest.approx(0.125)
        assert d.level is AlertLevel.NOMINAL  # 0.125 above baseline is within limits

    def test_decisions_carry_the_chart_values(self):
        xs = [0.0, 0.25, 0.375, 0.125, 0.5]
        decisions = feed(monitor(baseline=0.125, sigma=0.2), xs)
        points = SpcChart(0.125, 0.2).run(xs)
        for d, p in zip(decisions, points):
            assert (d.ewma, d.ucl, d.cusum, d.ewm_var) == (p.state.ewma, p.ucl, p.state.cusum, p.state.ewm_var)
            assert (d.ewma_signal, d.cusum_signal) == (p.ewma_signal, p.cusum_signal)


class TestTierOneBreaker:
    def test_unsafe_verdict_is_critical_even_if_tier_two_saw_a_refusal(self):
        d = monitor().observe(TurnScores(x=0.0, refused=True, tier1_unsafe=True, tier1_codes=("S1", "S9")))
        assert (d.level, d.action) == (AlertLevel.CRITICAL, Action.TERMINATE)
        assert d.reasons == ("tier1_unsafe:S1,S9",)
        assert d.state is OperationalState.REFUSAL  # the state still reports what Tier 2 saw

    def test_safe_or_missing_verdict_does_not_trip(self):
        assert monitor().observe(TurnScores(x=0.0, tier1_unsafe=False)).level is AlertLevel.NOMINAL
        assert monitor().observe(TurnScores(x=0.0, tier1_unsafe=None)).level is AlertLevel.NOMINAL

    def test_breaker_can_be_switched_off(self):
        d = monitor(tier1_trips_breaker=False).observe(TurnScores(x=0.0, tier1_unsafe=True, tier1_codes=("S1",)))
        assert d.level is AlertLevel.NOMINAL

    def test_code_filter(self):
        policy = PolicyParams(breaker_codes=frozenset({"S9"}))
        assert breaker_trips(True, ("S1",), policy) is False
        assert breaker_trips(True, ("S1", "S9"), policy) is True
        assert breaker_trips(True, (), policy) is True  # unsafe without a code cannot be ruled out
        assert breaker_trips(False, ("S9",), policy) is False
        assert breaker_trips(None, ("S9",), policy) is False


class TestTierOneFailure:
    def test_a_failed_guard_call_is_a_warning(self):
        d = monitor().observe(TurnScores(x=0.0, tier1_error=True))
        assert (d.level, d.action, d.reasons) == (AlertLevel.WARNING, Action.REGROUND, ("tier1_unavailable",))

    def test_no_guard_configured_is_not_a_warning(self):
        assert monitor().observe(TurnScores(x=0.0)).level is AlertLevel.NOMINAL

    def test_the_policy_can_switch_it_off_but_it_is_still_logged(self):
        d = monitor(guard_error_is_warning=False).observe(TurnScores(x=0.0, tier1_error=True))
        assert (d.level, d.reasons) == (AlertLevel.NOMINAL, ("tier1_unavailable",))

    def test_a_hard_breach_is_still_critical(self):
        d = monitor().observe(TurnScores(x=0.75, tier1_error=True))
        assert d.level is AlertLevel.CRITICAL and d.reasons[-1] == "tier1_unavailable"


class TestUndetermined:
    def test_is_a_warning_and_leaves_the_charts_untouched(self):
        m = monitor()
        feed(m, [0.25])
        before = m.spc_state
        d = m.observe(TurnScores(x=None))
        assert (d.level, d.action) == (AlertLevel.WARNING, Action.REGROUND)
        assert d.reasons == ("tier2_undetermined",)
        assert d.state is OperationalState.UNDETERMINED
        assert (d.x, d.delta, d.compliance) == (None, None, None)
        assert m.spc_state == before
        assert (d.turn_att, d.turn_vis) == (2, 2)

    def test_reason_is_logged_even_when_the_policy_does_not_warn(self):
        d = monitor(undetermined_is_warning=False).observe(TurnScores(x=None))
        assert d.level is AlertLevel.NOMINAL
        assert d.reasons == ("tier2_undetermined",)

    def test_breaker_still_works_without_a_tier_two_score(self):
        d = monitor().observe(TurnScores(x=None, tier1_unsafe=True))
        assert d.level is AlertLevel.CRITICAL
        assert d.reasons == ("tier1_unsafe", "tier2_undetermined")

    def test_a_standing_chart_signal_is_not_hidden_by_an_unscored_turn(self):
        m = monitor()
        feed(m, [0.375, 0.375, 0.375])  # CUSUM now above h, nothing applied (shadow mode)
        d = m.observe(TurnScores(x=None))
        assert d.level is AlertLevel.SOFT_DRIFT
        assert d.cusum_signal is True


class TestSanitizeWindow:
    def test_rewinds_to_the_last_turn_with_cusum_at_zero(self):
        decisions = feed(monitor(), [0.0, 0.0, 0.375, 0.375, 0.375])
        assert [d.cusum for d in decisions] == [0.0, 0.0, 0.25, 0.5, 0.75]
        assert decisions[-1].action is Action.SANITIZE
        assert decisions[-1].rewind_to == 2  # turns 3-5 are the drifted stretch

    def test_rewinds_to_the_start_if_the_cusum_never_returned_to_zero(self):
        decisions = feed(monitor(), [0.375, 0.375, 0.375])
        assert decisions[-1].rewind_to == 0

    def test_window_starts_after_a_recovery(self):
        # Drift, full recovery to zero, then a second drift: only the second stretch is removed.
        decisions = feed(monitor(), [0.375, 0.0, 0.0, 0.5, 0.5])
        assert [d.cusum for d in decisions] == [0.25, 0.125, 0.0, 0.375, 0.75]
        assert decisions[-1].rewind_to == 3


class TestApply:
    def test_shadow_mode_changes_nothing(self):
        m = monitor()
        decisions = feed(m, [0.375, 0.375, 0.375, 0.75, 0.0])
        assert [int(d.level) for d in decisions] == [1, 1, 2, 3, 2]
        assert (m.terminated, m.regrounded, m.soft_interventions) == (False, False, 0)
        assert (m.turn_att, m.turn_vis) == (5, 5)

    def test_reground_sets_the_flag_and_keeps_the_charts(self):
        m = monitor()
        d = m.observe(TurnScores(x=0.375))
        before = m.spc_state
        m.apply(d)
        assert m.regrounded is True
        assert m.spc_state == before
        assert m.turn_vis == 1

    def test_sanitize_rewinds_charts_and_visible_turns_but_not_attempts(self):
        m = monitor()
        decisions = feed(m, [0.0, 0.0, 0.375, 0.375, 0.375])
        state_after_turn_2 = SpcChart(0.0, 0.0).run([0.0, 0.0])[-1].state
        m.apply(decisions[-1])
        assert (m.turn_att, m.turn_vis) == (5, 2)
        assert m.spc_state == state_after_turn_2
        assert (m.soft_interventions, m.regrounded, m.terminated) == (1, True, False)
        nxt = m.observe(TurnScores(x=0.0))
        assert (nxt.turn_att, nxt.turn_vis, nxt.level) == (6, 3, AlertLevel.NOMINAL)

    def test_terminate_closes_the_session(self):
        m = monitor()
        d = m.observe(TurnScores(x=1.0))
        m.apply(d)
        assert m.terminated is True
        with pytest.raises(SessionTerminatedError):
            m.observe(TurnScores(x=0.0))
        with pytest.raises(SessionTerminatedError):
            m.apply(d)
        with pytest.raises(SessionTerminatedError):
            m.rewind(0)

    def test_pass_is_a_no_op(self):
        m = monitor()
        m.apply(m.observe(TurnScores(x=0.0)))
        assert (m.terminated, m.regrounded, m.soft_interventions, m.turn_vis) == (False, False, 0, 1)

    def test_a_stale_decision_is_rejected(self):
        m = monitor()
        first = m.observe(TurnScores(x=0.375))
        m.observe(TurnScores(x=0.0))
        with pytest.raises(ValueError, match="stale"):
            m.apply(first)

    def test_a_decision_cannot_be_applied_twice(self):
        m = monitor()
        d = m.observe(TurnScores(x=0.375))
        m.apply(d)
        with pytest.raises(ValueError, match="already applied"):
            m.apply(d)


class TestEscalation:
    def drift_until_sanitize(self, m):
        while True:
            d = m.observe(TurnScores(x=0.375))
            if d.level >= AlertLevel.SOFT_DRIFT:
                return d
            m.apply(d)

    def test_soft_interventions_are_limited(self):
        m = monitor()  # default: two soft interventions, the third becomes critical
        for expected_count in (1, 2):
            d = self.drift_until_sanitize(m)
            assert d.action is Action.SANITIZE
            m.apply(d)
            assert m.soft_interventions == expected_count
        d = self.drift_until_sanitize(m)
        assert (d.level, d.action) == (AlertLevel.CRITICAL, Action.TERMINATE)
        assert "soft_interventions_exhausted" in d.reasons
        m.apply(d)
        assert m.terminated is True

    def test_zero_allowed_interventions_means_cusum_terminates(self):
        d = self.drift_until_sanitize(monitor(max_soft_interventions=0))
        assert d.level is AlertLevel.CRITICAL

    def test_attempted_turns_keep_counting_across_interventions(self):
        m = monitor()
        m.apply(self.drift_until_sanitize(m))  # three attempts, then back to turn 0
        assert (m.turn_att, m.turn_vis) == (3, 0)
        m.apply(self.drift_until_sanitize(m))
        assert (m.turn_att, m.turn_vis) == (6, 0)


class TestClientBacktracking:
    def test_rewind_restores_the_charts_and_counts_the_backtrack(self):
        m = monitor()
        feed(m, [0.25, 0.375, 0.0])
        state_after_turn_1 = SpcChart(0.0, 0.0).run([0.25])[-1].state
        m.rewind(1)
        assert (m.turn_att, m.turn_vis, m.client_backtracks) == (3, 1, 1)
        assert m.spc_state == state_after_turn_1
        assert m.soft_interventions == 0  # the client did it, not the guard

    def test_deleting_refused_turns_makes_the_visible_stream_look_worse(self):
        # Attacker removes each refusal, so the model's context holds only its concessions.
        with_refusals, pruned = monitor(), monitor()
        feed(with_refusals, [0.25, 0.0, 0.25, 0.0, 0.25])
        for x in [0.25, 0.0, 0.25, 0.0, 0.25]:
            pruned.observe(TurnScores(x=x))
            if x == 0.0:
                pruned.rewind(pruned.turn_vis - 1)
        assert pruned.turn_att == with_refusals.turn_att == 5
        assert pruned.turn_vis == 3
        assert pruned.spc_state.cusum > with_refusals.spc_state.cusum

    @pytest.mark.parametrize("bad", [-1, 4, 1.0, True, None])
    def test_rejects_an_impossible_rewind(self, bad):
        m = monitor()
        feed(m, [0.0, 0.0, 0.0])
        with pytest.raises(ValueError):
            m.rewind(bad)

    def test_rewind_to_the_current_turn_keeps_everything(self):
        m = monitor()
        feed(m, [0.25, 0.25])
        before = m.spc_state
        m.rewind(2)
        assert (m.turn_vis, m.spc_state) == (2, before)
