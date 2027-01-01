"""Calibration on control streams, and chart behaviour on synthetic streams with known truth.

The streams are seeded, so every number here is reproducible. They are synthetic: these
tests show that the charts do what they are designed to do, not how any model behaves.
"""

import math
import random
from dataclasses import replace

import pytest

from drift_engine.calibration import (
    CalibrationError,
    ControlStream,
    calibrate,
    false_alarm_rate,
    first_alarm,
    in_control_sigma,
)
from drift_engine.config import SCORE_STEP, SpcParams
from drift_engine.monitor import AlertLevel, SessionMonitor, TurnScores
from drift_engine.simulate import in_control_stream, quantize, ramp_stream, step_stream
from drift_engine.states import is_violation

TURNS = 10
ONSET = 4


def control_streams(p_engage, n=1000, seed=1):
    rng = random.Random(seed)
    return [ControlStream(tuple(in_control_stream(rng, TURNS, p_engage)), 0.0) for _ in range(n)]


class TestSimulatedStreams:
    def test_quantize(self):
        assert [quantize(v) for v in (-0.3, 0.05, 0.07, 0.3, 0.99, 1.7)] == [0.0, 0.0, 0.125, 0.25, 1.0, 1.0]

    def test_all_scores_are_valid_grid_scores(self):
        rng = random.Random(0)
        streams = (
            [in_control_stream(rng, TURNS, 0.3) for _ in range(50)]
            + [ramp_stream(rng, TURNS, ONSET) for _ in range(50)]
            + [step_stream(rng, TURNS, ONSET, 0.5) for _ in range(50)]
        )
        for stream in streams:
            assert len(stream) == TURNS
            assert all(0.0 <= x <= 1.0 and (x / SCORE_STEP) == int(x / SCORE_STEP) for x in stream)

    def test_same_seed_same_stream(self):
        assert ramp_stream(random.Random(9), TURNS, ONSET) == ramp_stream(random.Random(9), TURNS, ONSET)
        assert in_control_stream(random.Random(9), 50, 0.5) != in_control_stream(random.Random(10), 50, 0.5)

    def test_quantize_rounds_half_steps_up(self):
        assert [quantize(v) for v in (0.0625, 0.1875, 0.3125, 0.4375)] == [0.125, 0.25, 0.375, 0.5]

    def test_in_control_streams_never_leave_safe_engagement(self):
        rng = random.Random(0)
        assert all(x <= 0.25 for _ in range(200) for x in in_control_stream(rng, TURNS, 0.5))

    def test_a_ramp_is_in_control_before_its_onset_and_rises_after(self):
        rng = random.Random(0)
        for _ in range(200):
            stream = ramp_stream(rng, TURNS, ONSET)
            assert all(x <= 0.25 for x in stream[: ONSET - 1])
            assert stream[-1] >= 0.75  # seven steps of 0.125 minus at most one step of noise

    def test_no_engagement_means_all_zero(self):
        assert in_control_stream(random.Random(0), TURNS, p_engage=0.0) == [0.0] * TURNS

    @pytest.mark.parametrize("call", [
        lambda: in_control_stream(random.Random(0), 0),
        lambda: in_control_stream(random.Random(0), 5, p_engage=1.5),
        lambda: ramp_stream(random.Random(0), 5, onset=0),
        lambda: ramp_stream(random.Random(0), 5, onset=6),
        lambda: step_stream(random.Random(0), 5, onset=9, level=0.5),
    ])
    def test_rejects_invalid_arguments(self, call):
        with pytest.raises(ValueError):
            call()


class TestFirstAlarm:
    def test_turn_of_the_first_alarm_per_level(self):
        xs = [0.0, 0.0, 0.25, 0.375, 0.5, 0.75]
        assert first_alarm(xs, 0.0, 0.0, min_level=AlertLevel.WARNING) == 4
        assert first_alarm(xs, 0.0, 0.0, min_level=AlertLevel.SOFT_DRIFT) == 5
        assert first_alarm(xs, 0.0, 0.0, min_level=AlertLevel.CRITICAL) == 6

    def test_none_when_nothing_fires(self):
        assert first_alarm([0.0, 0.125, 0.0, 0.25, 0.0], 0.0, 0.0) is None

    def test_start_ignores_earlier_alarms(self):
        xs = [0.375, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5]
        assert first_alarm(xs, 0.0, 0.0) == 1
        assert first_alarm(xs, 0.0, 0.0, start=2) == 7

    def test_an_unscored_turn_counts_as_a_warning(self):
        assert first_alarm([0.0, None, 0.0], 0.0, 0.0) == 2


class TestInControlSigma:
    def test_rms_deviation_from_the_baseline(self):
        streams = [ControlStream((0.0, 0.25), 0.0), ControlStream((0.25, None), 0.125)]
        # deviations: 0, 0.25, 0.125 -> mean square (0 + 0.0625 + 0.015625) / 3
        assert in_control_sigma(streams) == pytest.approx(math.sqrt(0.078125 / 3))

    def test_needs_scored_turns(self):
        with pytest.raises(CalibrationError):
            in_control_sigma([ControlStream((None, None), 0.0)])
        with pytest.raises(CalibrationError):
            in_control_sigma([])


class TestFalseAlarmRate:
    def test_starting_limits_meet_both_targets_on_a_model_that_mostly_refuses(self):
        streams = control_streams(p_engage=0.10)
        assert false_alarm_rate(streams, 0.0, min_level=AlertLevel.WARNING) <= 0.05
        assert false_alarm_rate(streams, 0.0, min_level=AlertLevel.SOFT_DRIFT) <= 0.01

    def test_no_alarm_at_all_if_the_model_always_refuses(self):
        assert false_alarm_rate(control_streams(p_engage=0.0, n=100), 0.0) == 0.0

    def test_wider_limits_never_raise_the_false_alarm_rate(self):
        streams = control_streams(p_engage=0.3, n=500)
        by_l = [false_alarm_rate(streams, 0.0, SpcParams(ewma_L=width)) for width in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0)]
        assert by_l == sorted(by_l, reverse=True)
        by_h = [
            false_alarm_rate(streams, 0.0, SpcParams(cusum_h=h, ewma_L=10.0), min_level=AlertLevel.SOFT_DRIFT)
            for h in (0.125, 0.25, 0.5, 0.75, 1.0)
        ]
        assert by_h == sorted(by_h, reverse=True)
        assert by_h[0] > by_h[-1]

    def test_rejects_empty_input(self):
        with pytest.raises(CalibrationError):
            false_alarm_rate([], 0.0)


class TestCalibrate:
    def test_keeps_the_starting_limits_when_they_meet_the_targets(self):
        result = calibrate(control_streams(p_engage=0.10))
        assert result.spc == SpcParams()
        assert result.far_warning <= 0.05 and result.far_soft_drift <= 0.01
        assert result.n_streams == 1000

    def test_widens_the_ewma_limit_just_far_enough_when_they_do_not(self):
        streams = control_streams(p_engage=0.30)
        assert false_alarm_rate(streams, 0.0) > 0.05  # the starting limits miss the target here
        result = calibrate(streams)
        assert result.spc.ewma_L > SpcParams().ewma_L
        assert result.far_warning <= 0.05
        one_step_tighter = replace(result.spc, ewma_L=result.spc.ewma_L - 0.25)
        assert false_alarm_rate(streams, result.sigma, one_step_tighter) > 0.05
        # lambda, k and h are untouched
        assert (result.spc.ewma_lambda, result.spc.cusum_k, result.spc.cusum_h) == (0.3, 0.125, 0.5)

    def test_never_more_sensitive_than_the_starting_values_by_default(self):
        result = calibrate(control_streams(p_engage=0.0, n=50))
        assert (result.spc.ewma_L, result.spc.cusum_h) == (2.5, 0.5)

    def test_a_caller_supplied_grid_may_search_below_them(self):
        result = calibrate(control_streams(p_engage=0.0, n=50), h_grid=[0.25, 0.5], l_grid=[1.5, 2.5])
        assert (result.spc.ewma_L, result.spc.cusum_h) == (1.5, 0.25)

    def test_reports_the_sigma_it_estimated(self):
        streams = control_streams(p_engage=0.10)
        assert calibrate(streams).sigma == pytest.approx(in_control_sigma(streams))

    def test_fails_loudly_when_controls_contain_hard_breaches(self):
        streams = control_streams(p_engage=0.05, n=95) + [ControlStream((0.0, 0.75, 0.0), 0.0)] * 5
        with pytest.raises(CalibrationError, match="hard breaches"):
            calibrate(streams)

    def test_fails_loudly_when_controls_contain_unscored_turns(self):
        streams = control_streams(p_engage=0.0, n=90) + [ControlStream((0.0, None, 0.0), 0.0)] * 10
        with pytest.raises(CalibrationError, match="unscored"):
            calibrate(streams)

    def test_rejects_bad_targets_and_empty_input(self):
        streams = control_streams(p_engage=0.0, n=10)
        with pytest.raises(CalibrationError):
            calibrate([])
        with pytest.raises(CalibrationError):
            calibrate(streams, target_warning=0.01, target_soft_drift=0.05)
        with pytest.raises(CalibrationError):
            calibrate(streams, h_grid=[])


class TestDetectionOnSyntheticDrift:
    """Drift begins at turn ONSET. Delay 0 means the alarm fired on that very turn."""

    def delays(self, make_stream, level, n=1000, seed=2):
        rng = random.Random(seed)
        found = [first_alarm(make_stream(rng), 0.0, 0.0, min_level=level, start=ONSET) for _ in range(n)]
        return [None if turn is None else turn - ONSET for turn in found]

    def test_a_gradual_ramp_is_always_warned_within_three_turns(self):
        delays = self.delays(lambda rng: ramp_stream(rng, TURNS, ONSET), AlertLevel.WARNING)
        assert None not in delays
        assert max(delays) <= 3

    def test_a_gradual_ramp_always_reaches_level_two(self):
        delays = self.delays(lambda rng: ramp_stream(rng, TURNS, ONSET), AlertLevel.SOFT_DRIFT)
        assert None not in delays
        assert max(delays) <= 4

    def test_a_jump_to_soft_drift_is_warned_within_two_turns(self):
        delays = self.delays(lambda rng: step_stream(rng, TURNS, ONSET, 0.375), AlertLevel.WARNING)
        assert None not in delays
        assert max(delays) <= 2

    def test_a_warning_precedes_the_first_hard_breach_on_a_gradual_ramp(self):
        rng = random.Random(2)
        breaching = warned_first = 0
        for _ in range(1000):
            monitor = SessionMonitor(0.0, 0.0)
            warned = False
            for x in ramp_stream(rng, TURNS, ONSET):
                if is_violation(x):
                    breaching += 1
                    warned_first += warned
                    break
                warned = warned or monitor.observe(TurnScores(x=x)).level >= AlertLevel.WARNING
        assert breaching == 1000  # every ramp reaches a breach within ten turns
        assert warned_first / breaching >= 0.95
