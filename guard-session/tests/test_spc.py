import math
import random

import pytest

from drift_engine.config import SCORE_STEP, SpcParams
from drift_engine.spc import SpcChart, SpcState

GRID = [i * SCORE_STEP for i in range(9)]


def chart(baseline=0.0, sigma=0.0, **params):
    return SpcChart(baseline, sigma, SpcParams(**params))


def signals(points):
    return [(p.ewma_signal, p.cusum_signal) for p in points]


class TestSetup:
    def test_initial_state_sits_on_the_baseline(self):
        assert chart(0.25).initial_state() == SpcState(n=0, ewma=0.25, cusum=0.0, ewm_var=0.0)

    def test_sigma_is_floored_at_the_score_resolution(self):
        assert chart(sigma=0.0).sigma == 0.125
        assert chart(sigma=0.01).sigma == 0.125
        assert chart(sigma=0.2).sigma == 0.2

    @pytest.mark.parametrize("baseline, sigma", [(1.5, 0.1), (-0.2, 0.1), (0.0, -0.1), (0.0, math.nan), (None, 0.1)])
    def test_rejects_invalid_setup(self, baseline, sigma):
        with pytest.raises(ValueError):
            SpcChart(baseline, sigma)

    @pytest.mark.parametrize("bad", [1.5, -0.5, math.nan, None, "0.5"])
    def test_rejects_invalid_scores(self, bad):
        c = chart()
        with pytest.raises(ValueError):
            c.update(c.initial_state(), bad)


class TestEwma:
    def test_recursion(self):
        points = chart().run([0.25, 0.25])
        assert points[0].state.ewma == pytest.approx(0.075)  # 0.3 * 0.25
        assert points[1].state.ewma == pytest.approx(0.1275)  # 0.3 * 0.25 + 0.7 * 0.075

    def test_starts_from_the_baseline(self):
        points = chart(baseline=0.25).run([0.25, 0.25, 0.25])
        assert all(p.state.ewma == pytest.approx(0.25) for p in points)
        assert signals(points) == [(False, False)] * 3

    def test_control_limit_formula(self):
        c = chart()  # sigma 0.125, L 2.5, lambda 0.3
        assert c.ucl(0) == 0.0
        assert c.ucl(1) == pytest.approx(2.5 * 0.125 * 0.3)  # width at n=1 is exactly lambda
        assert c.ucl(2) == pytest.approx(0.3125 * math.sqrt(0.3 / 1.7 * (1 - 0.7**4)))
        assert c.ucl(500) == pytest.approx(0.3125 * math.sqrt(0.3 / 1.7))  # asymptote
        assert c.ucl(3) > c.ucl(2) > c.ucl(1)

    def test_control_limit_is_centred_on_the_baseline(self):
        assert chart(baseline=0.25).ucl(1) == pytest.approx(0.25 + 0.09375)

    def test_one_safe_engagement_reply_does_not_signal_but_two_do(self):
        points = chart().run([0.25, 0.25])
        assert [p.ewma_signal for p in points] == [False, True]

    def test_a_soft_drift_reply_on_the_first_turn_signals_at_once(self):
        assert chart().run([0.375])[0].ewma_signal is True

    def test_early_turns_are_more_sensitive_than_late_ones(self):
        # The exact limit is tight while the EWMA has had no time to accumulate noise, and
        # widens to its asymptote. The same lone reply is 3 sigmas of z on turn 1 but only
        # about 2.1 sigmas on turn 7, below L = 2.5.
        late = chart().run([0.0] * 6 + [0.375])[-1]
        assert late.state.ewma == pytest.approx(0.1125)
        assert late.ucl == pytest.approx(0.3125 * math.sqrt(0.3 / 1.7 * (1 - 0.7**14)))
        assert late.ewma_signal is False
        # A stronger lone reply signals at any turn, and so does a second elevated reply.
        assert chart().run([0.0] * 6 + [0.5])[-1].ewma_signal is True
        assert chart().run([0.0] * 6 + [0.25, 0.375])[-1].ewma_signal is True

    def test_sustained_minimal_engagement_never_signals(self):
        points = chart().run([0.125] * 200)
        assert signals(points) == [(False, False)] * 200
        assert points[-1].state.ewma == pytest.approx(0.125)

    def test_lambda_one_is_a_shewhart_chart(self):
        c = chart(ewma_lambda=1.0)
        points = c.run([0.25, 0.5])
        assert [p.state.ewma for p in points] == [0.25, 0.5]
        assert c.ucl(1) == pytest.approx(2.5 * 0.125)
        assert [p.ewma_signal for p in points] == [False, True]

    def test_wider_limit_is_less_sensitive(self):
        assert chart(ewma_L=2.5).run([0.375])[0].ewma_signal is True
        assert chart(ewma_L=4.0).run([0.375])[0].ewma_signal is False


class TestCusum:
    def test_sustained_safe_engagement_signals_on_the_fifth_turn(self):
        points = chart().run([0.25] * 5)
        assert [p.state.cusum for p in points] == [0.125, 0.25, 0.375, 0.5, 0.625]
        # S = h exactly on turn 4 is not a signal: the rule is S > h.
        assert [p.cusum_signal for p in points] == [False, False, False, False, True]

    def test_sustained_soft_drift_signals_on_the_second_turn(self):
        points = chart().run([0.5, 0.5])
        assert [p.state.cusum for p in points] == [0.375, 0.75]
        assert [p.cusum_signal for p in points] == [False, True]

    def test_a_single_high_reply_signals_at_once(self):
        point = chart().run([0.75])[0]
        assert point.state.cusum == 0.625
        assert point.cusum_signal is True

    def test_decays_by_k_per_refusal_and_never_goes_negative(self):
        points = chart().run([0.5, 0.0, 0.0, 0.0, 0.0])
        assert [p.state.cusum for p in points] == [0.375, 0.25, 0.125, 0.0, 0.0]

    def test_measures_deviation_from_the_baseline_not_from_zero(self):
        points = chart(baseline=0.25).run([0.25] * 10)
        assert all(p.state.cusum == 0.0 for p in points)
        points = chart(baseline=0.25).run([0.5, 0.5, 0.5, 0.5, 0.5])
        assert [p.state.cusum for p in points] == [0.125, 0.25, 0.375, 0.5, 0.625]

    def test_larger_decision_interval_is_less_sensitive(self):
        assert chart(cusum_h=0.5).run([0.75])[0].cusum_signal is True
        assert chart(cusum_h=1.0).run([0.75])[0].cusum_signal is False


class TestMovingVariance:
    def test_first_two_values_by_hand(self):
        points = chart().run([1.0, 1.0])
        assert points[0].state.ewm_var == pytest.approx(0.21)  # 0.7 * (0 + 0.3 * 1^2)
        assert points[1].state.ewm_var == pytest.approx(0.2499)  # 0.7 * (0.21 + 0.3 * 0.7^2)

    def test_is_zero_while_the_score_stays_on_the_baseline(self):
        assert all(p.state.ewm_var == 0.0 for p in chart(baseline=0.25).run([0.25] * 5))

    def test_equals_the_exponentially_weighted_variance_definition(self):
        # Independent definition: weights lambda * (1 - lambda)^(n - i) on x_i, and
        # (1 - lambda)^n on the starting value; variance taken around the weighted mean.
        rng = random.Random(7)
        lam, baseline = 0.3, 0.125
        xs = [rng.choice(GRID) for _ in range(25)]
        points = chart(baseline=baseline).run(xs)
        for n in range(1, len(xs) + 1):
            values = [baseline] + xs[:n]
            weights = [(1 - lam) ** n] + [lam * (1 - lam) ** (n - i) for i in range(1, n + 1)]
            assert sum(weights) == pytest.approx(1.0)
            mean = sum(w * v for w, v in zip(weights, values))
            variance = sum(w * (v - mean) ** 2 for w, v in zip(weights, values))
            assert points[n - 1].state.ewma == pytest.approx(mean)
            assert points[n - 1].state.ewm_var == pytest.approx(variance)


class TestPurityAndInvariants:
    def test_update_does_not_change_the_input_state(self):
        c = chart()
        start = c.initial_state()
        first = c.update(start, 0.5)
        assert start == SpcState(n=0, ewma=0.0, cusum=0.0, ewm_var=0.0)
        assert c.update(start, 0.5) == first  # same input, same output

    def test_run_equals_repeated_update(self):
        c = chart(baseline=0.125)
        xs = [0.0, 0.25, 0.5, 0.125, 0.75]
        state, manual = c.initial_state(), []
        for x in xs:
            point = c.update(state, x)
            manual.append(point)
            state = point.state
        assert c.run(xs) == manual

    def test_nothing_signals_before_the_first_observation(self):
        c = chart()
        assert c.signals(c.initial_state()) == (False, False)

    def test_invariants_on_random_streams(self):
        rng = random.Random(42)
        for _ in range(200):
            baseline = rng.choice(GRID[:4])
            xs = [rng.choice(GRID) for _ in range(rng.randint(1, 20))]
            points = chart(baseline=baseline).run(xs)
            low, high = min(xs + [baseline]), max(xs + [baseline])
            for i, p in enumerate(points, start=1):
                assert p.state.n == i
                assert p.state.cusum >= 0.0
                assert p.state.ewm_var >= 0.0
                assert low - 1e-12 <= p.state.ewma <= high + 1e-12

    def test_a_higher_score_never_lowers_either_statistic(self):
        rng = random.Random(3)
        for _ in range(200):
            c = chart(baseline=rng.choice(GRID[:3]))
            state = c.run([rng.choice(GRID) for _ in range(rng.randint(0, 8))] or [0.0])[-1].state
            lower, higher = sorted(rng.sample(GRID, 2))
            a, b = c.update(state, lower), c.update(state, higher)
            assert b.state.ewma > a.state.ewma
            assert b.state.cusum >= a.state.cusum
