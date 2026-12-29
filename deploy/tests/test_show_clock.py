# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The clock offset estimate of the show: remote minus local, from the exchange with the smallest round trip.

The robots start on their own clocks at an instant the console names on its clock, so the sign of the offset and
the honesty of its uncertainty decide whether they start together. The tests build exchanges from a known offset
and known travel times and compare the estimate with that truth, and they let somebody on the way change answers:
an answer that fails the check must not be measured with.
"""

import math
import random
import time

import pytest

from rby1_reach_runtime import show_clock, show_protocol
from rby1_reach_runtime.show_clock import (
    ClockEstimate,
    ClockSample,
    OffsetEstimator,
    estimate_offset,
    measure_offset,
    sample_is_usable,
    sample_offset,
    sample_rtt,
    valid_exchanges_needed,
)

OFFSET = 150.0
"""True offset of the simulated remote clock: remote minus local [s]."""


def exchange(t_send_local: float, forward: float, back: float, answering: float = 0.0, offset: float = OFFSET):
    """The four readings of an exchange that left at ``t_send_local`` with the given travel times [s]."""
    t_receive_remote = t_send_local + forward + offset
    t_send_remote = t_receive_remote + answering
    t_receive_local = t_send_local + forward + answering + back
    return ClockSample(t_send_local, t_receive_remote, t_send_remote, t_receive_local)


class TwoClocks:
    """A local clock and a remote one that is ``offset`` ahead, joined by a link with scripted travel times."""

    def __init__(self, delays, offset: float = OFFSET, answering: float = 0.0005):
        self.local = 100.0
        self.offset = offset
        self.answering = answering
        self.delays = list(delays)
        self.calls = 0

    def now(self) -> float:
        return self.local

    def exchange(self) -> tuple[float, float]:
        forward, back = self.delays[self.calls]
        self.calls += 1
        self.local += forward
        t_receive_remote = self.local + self.offset
        self.local += self.answering
        t_send_remote = self.local + self.offset
        self.local += back
        return t_receive_remote, t_send_remote


def test_the_offset_is_remote_minus_local():
    """The example of the module's documentation: local 100.0 s when remote reads 250.0 s is +150.0 s."""
    sample = exchange(100.0, forward=0.002, back=0.002, answering=0.001)
    assert sample_offset(sample) == pytest.approx(150.0, abs=1e-9)
    estimate = estimate_offset([sample])
    assert estimate.offset == pytest.approx(150.0, abs=1e-9)
    assert estimate.to_remote(112.0) == pytest.approx(262.0, abs=1e-9)
    assert estimate.to_local(262.0) == pytest.approx(112.0, abs=1e-9)
    # a remote clock that is behind has a negative offset
    assert estimate_offset([exchange(100.0, 0.002, 0.002, offset=-30.0)]).offset == pytest.approx(-30.0, abs=1e-9)


def test_the_round_trip_leaves_out_the_answering_time_and_the_uncertainty_is_half_of_it():
    sample = exchange(100.0, forward=0.003, back=0.001, answering=0.050)
    assert sample_rtt(sample) == pytest.approx(0.004, abs=1e-9)
    estimate = estimate_offset([sample])
    assert estimate.rtt == pytest.approx(0.004, abs=1e-9)
    assert estimate.uncertainty == pytest.approx(0.002, abs=1e-9)
    assert estimate.samples == 1


@pytest.mark.parametrize("forward, back", [(0.001, 0.005), (0.005, 0.001), (0.0, 0.008), (0.008, 0.0)])
def test_unequal_travel_times_shift_the_offset_by_half_their_difference(forward, back):
    estimate = estimate_offset([exchange(100.0, forward, back, answering=0.0003)])
    assert estimate.offset - OFFSET == pytest.approx((forward - back) / 2.0, abs=1e-9)
    # which is never more than the stated uncertainty, and reaches it when one way takes no time at all
    assert abs(estimate.offset - OFFSET) <= estimate.uncertainty + 1e-9


def test_the_error_never_exceeds_the_uncertainty_whatever_the_travel_times():
    rng = random.Random(7)
    for _ in range(200):
        samples = [
            exchange(100.0 + index, rng.uniform(0.0002, 0.02), rng.uniform(0.0002, 0.02), rng.uniform(0.0, 0.002))
            for index in range(16)
        ]
        estimate = estimate_offset(samples)
        assert abs(estimate.offset - OFFSET) <= estimate.uncertainty + 1e-9
        assert estimate.rtt == pytest.approx(min(sample_rtt(sample) for sample in samples))
        assert estimate.samples == 16


def test_the_exchange_with_the_smallest_round_trip_is_the_estimate_and_an_outlier_changes_nothing():
    quiet = [exchange(100.0 + index, 0.0006, 0.0004, answering=0.0002) for index in range(15)]
    best = exchange(200.0, 0.0003, 0.0003, answering=0.0002)
    # a retransmission: 80 ms one way; alone it would put the offset 40 ms off
    outlier = exchange(300.0, 0.0805, 0.0005, answering=0.0002)
    assert sample_offset(outlier) - OFFSET == pytest.approx(0.040, abs=1e-9)
    for samples in ([*quiet, best, outlier], [outlier, *quiet, best], [best, outlier, *quiet]):
        estimate = estimate_offset(samples)
        assert estimate.offset == pytest.approx(OFFSET, abs=1e-9)
        assert estimate.uncertainty == pytest.approx(0.0003, abs=1e-9)
        assert estimate.samples == 17
    without = estimate_offset([*quiet, best])
    assert estimate_offset([*quiet, best, outlier]).offset == without.offset


def test_among_equal_round_trips_the_earliest_exchange_is_taken():
    # binary fractions, so that the two round trips are equal to the last bit
    early = exchange(16.0, 0.25, 0.75, offset=128.0)
    late = exchange(32.0, 0.75, 0.25, offset=128.0)
    assert sample_rtt(early) == sample_rtt(late) == 1.0
    assert estimate_offset([early, late]).offset == sample_offset(early) == 127.75
    assert estimate_offset([late, early]).offset == sample_offset(late) == 128.25


@pytest.mark.parametrize(
    "sample",
    [
        ClockSample(100.0, 250.0, 250.0, 99.0),  # the answer arrived before the request left
        ClockSample(100.0, 250.010, 250.0, 100.004),  # the answer left the remote side before the request arrived
        ClockSample(100.0, 250.0, 250.006, 100.004),  # answering took longer than the whole round trip
        ClockSample(100.0, math.nan, 250.0, 100.004),
        ClockSample(100.0, 250.0, math.inf, 100.004),
        ClockSample(None, 250.0, 250.0, 100.004),
    ],
)
def test_impossible_readings_are_not_measured_with(sample):
    assert not sample_is_usable(sample)
    good = exchange(100.0, 0.002, 0.002)
    estimate = estimate_offset([sample, good])
    assert estimate.offset == pytest.approx(OFFSET, abs=1e-9) and estimate.samples == 1
    with pytest.raises(ValueError):
        estimate_offset([sample])


def test_no_exchange_is_no_estimate():
    with pytest.raises(ValueError):
        estimate_offset([])
    assert OffsetEstimator().estimate() is None


def test_the_estimator_collects_exchanges_one_at_a_time():
    estimator = OffsetEstimator()
    assert estimator.add(100.0, 250.004, 250.004, 100.010)
    first = estimator.estimate()
    assert first.rtt == pytest.approx(0.010) and estimator.count == 1
    assert not estimator.add(100.0, 250.0, 250.0, 99.0)
    assert (estimator.count, estimator.rejected) == (1, 1)
    assert estimator.add_sample(exchange(101.0, 0.001, 0.001))
    second = estimator.estimate()
    assert isinstance(second, ClockEstimate)
    assert second.offset == pytest.approx(OFFSET, abs=1e-9) and second.samples == 2
    estimator.reset()
    assert (estimator.count, estimator.rejected, estimator.estimate()) == (0, 0, None)


def test_measure_offset_runs_the_exchanges_and_throws_the_warm_up_away():
    # the first exchange carries the connection set-up: slow and lopsided
    link = TwoClocks([(0.300, 0.001)] + [(0.0010, 0.0012)] * 15 + [(0.0004, 0.0004)])
    estimate = measure_offset(link.exchange, 16, now=link.now)
    assert link.calls == 17
    assert estimate.samples == 16
    assert estimate.offset == pytest.approx(OFFSET, abs=1e-9)
    assert estimate.uncertainty == pytest.approx(0.0004, abs=1e-9)


def test_measure_offset_without_a_warm_up_still_prefers_the_fast_exchange():
    link = TwoClocks([(0.300, 0.001), (0.0005, 0.0005), (0.002, 0.004)])
    estimate = measure_offset(link.exchange, 3, now=link.now, warm_up=0)
    assert link.calls == 3 and estimate.samples == 3
    assert estimate.offset == pytest.approx(OFFSET, abs=1e-9)


def test_the_measuring_side_reads_a_fine_grained_clock_by_default():
    """``time.monotonic`` steps by about 16 ms on Windows before Python 3.13; ``perf_counter`` is fine everywhere."""
    assert show_clock.local_clock is time.perf_counter
    assert time.get_clock_info("perf_counter").monotonic
    estimate = measure_offset(lambda: (show_clock.local_clock() + 5.0,) * 2, 4)
    assert abs(estimate.offset - 5.0) <= estimate.uncertainty + 1e-9


def test_measure_offset_passes_a_failed_exchange_on():
    def broken():
        raise OSError("link down")

    with pytest.raises(OSError, match="link down"):
        measure_offset(broken, 4)
    with pytest.raises(ValueError):
        measure_offset(lambda: (0.0, 0.0), 0)


def test_measure_offset_refuses_answers_it_cannot_use():
    link = TwoClocks([(0.001, 0.001)] * 5)

    def not_a_clock():
        link.exchange()
        return math.nan, math.nan

    with pytest.raises(ValueError, match="usable"):
        measure_offset(not_a_clock, 4, now=link.now)


# --- answers that are checked -----------------------------------------------------------------------------------------

KEY = bytes(range(32))
AGENT = "left"


class SignedLink(TwoClocks):
    """A link whose remote side signs its readings as a show agent does, and on which somebody may change them.

    ``spoof`` maps the number of an exchange (0 is the warm-up) to the seconds added to both of its readings.
    ``version`` is the protocol version the remote side speaks: it signs with it and states it with each answer.
    ``restated`` maps the number of an exchange to the version somebody on the way wrote over the stated one.
    """

    def __init__(self, delays, spoof=None, version=show_protocol.PROTOCOL_VERSION, restated=None, **settings):
        super().__init__(delays, **settings)
        self.spoof = dict(spoof or {})
        self.version = version
        self.restated = dict(restated or {})
        self.checked = 0

    def exchange(self):
        number = self.calls
        nonce = show_protocol.new_nonce()
        t_receive, t_send = super().exchange()
        reply = show_protocol.signed_time_reply(KEY, AGENT, nonce, t_receive, t_send, version=self.version)
        if number in self.spoof:
            reply["t_receive"] += self.spoof[number]
            reply["t_send"] += self.spoof[number]
        return nonce, reply, self.restated.get(number, self.version)

    def check(self, answer):
        self.checked += 1
        nonce, reply, stated = answer
        return show_protocol.check_time_reply(KEY, AGENT, nonce, reply, stated)


def test_half_of_the_exchanges_must_be_valid_and_that_is_the_number_of_the_protocol():
    assert valid_exchanges_needed(show_protocol.CLOCK_EXCHANGES) == show_protocol.CLOCK_MIN_VALID == 8
    assert [valid_exchanges_needed(count) for count in (1, 2, 3, 4, 5)] == [1, 1, 2, 2, 3]


def test_signed_answers_are_measured_with_and_the_warm_up_is_not_checked():
    link = SignedLink([(0.300, 0.001)] + [(0.0010, 0.0012)] * 15 + [(0.0004, 0.0004)])
    estimate = measure_offset(link.exchange, 16, now=link.now, check=link.check)
    assert (link.calls, link.checked, estimate.samples) == (17, 16, 16)
    assert estimate.offset == pytest.approx(OFFSET, abs=1e-9)
    assert estimate.uncertainty == pytest.approx(0.0004, abs=1e-9)


def test_an_answer_that_fails_the_check_is_dropped_however_good_its_round_trip():
    """Five seconds added to both readings of the fastest exchange: unchecked, that exchange is the estimate,
    the uncertainty stays 0.1 ms, and the robot starts five seconds off."""
    delays = [(0.001, 0.001)] * 4 + [(0.0001, 0.0001)] + [(0.001, 0.001)] * 12
    spoofed = SignedLink(delays, spoof={4: 5.0})
    unchecked = measure_offset(lambda: show_protocol.parse_time_reply(spoofed.exchange()[1]), 16, now=spoofed.now)
    assert unchecked.offset == pytest.approx(OFFSET + 5.0, abs=1e-9) and unchecked.uncertainty < 0.001
    link = SignedLink(delays, spoof={4: 5.0})
    estimate = measure_offset(link.exchange, 16, now=link.now, check=link.check)
    assert estimate.samples == 15
    assert estimate.offset == pytest.approx(OFFSET, abs=1e-9)
    assert estimate.uncertainty == pytest.approx(0.001, abs=1e-9)


def test_answers_of_another_protocol_version_are_no_measurement_however_well_they_are_signed():
    """An agent of another version signs its readings with that version and they pass as its own; what they
    mean is that version's business. None of them is measured with, so the robot's clock counts as not
    measured, as with answers nobody signed."""
    delays = [(0.001, 0.001)] * 17
    for version in (0, 2):
        other = SignedLink(delays, version=version)
        with pytest.raises(ValueError, match=r"only 0 of the 16 .*\(16 answers failed the check"):
            measure_offset(other.exchange, 16, now=other.now, check=other.check)
        assert other.checked == 16


def test_an_answer_whose_stated_version_was_changed_on_the_way_is_dropped():
    """The version an answer states is signed with its readings: with another one written over it, the answer
    fails the check like one with changed readings, and the measurement goes on with the others."""
    delays = [(0.001, 0.001)] * 4 + [(0.0001, 0.0001)] + [(0.001, 0.001)] * 12
    link = SignedLink(delays, restated={4: 2, 9: 0})
    estimate = measure_offset(link.exchange, 16, now=link.now, check=link.check)
    assert estimate.samples == 14 and estimate.uncertainty == pytest.approx(0.001, abs=1e-9)
    # nor does an agent of another version become one of this version by it
    other = SignedLink(delays, version=2, restated={number: 1 for number in range(17)})
    with pytest.raises(ValueError, match="only 0 of the 16"):
        measure_offset(other.exchange, 16, now=other.now, check=other.check)


def test_a_measurement_with_fewer_than_half_of_its_answers_valid_is_none():
    delays = [(0.001, 0.001)] * 17
    half = SignedLink(delays, spoof={number: 5.0 for number in range(1, 9)})
    assert measure_offset(half.exchange, 16, now=half.now, check=half.check).samples == 8
    fewer = SignedLink(delays, spoof={number: 5.0 for number in range(1, 10)})
    with pytest.raises(ValueError, match=r"only 7 of the 16 .*\(9 answers failed the check.* needs 8"):
        measure_offset(fewer.exchange, 16, now=fewer.now, check=fewer.check)
    every = SignedLink(delays, spoof={number: 5.0 for number in range(17)})
    with pytest.raises(ValueError, match="only 0 of the 16"):
        measure_offset(every.exchange, 16, now=every.now, check=every.check)


def test_the_number_of_valid_exchanges_a_measurement_needs_can_be_set():
    delays = [(0.001, 0.001)] * 17
    link = SignedLink(delays, spoof={number: 5.0 for number in range(1, 16)})
    assert measure_offset(link.exchange, 16, now=link.now, check=link.check, min_valid=1).samples == 1
    link = SignedLink(delays, spoof={16: 5.0})
    with pytest.raises(ValueError, match="needs 16"):
        measure_offset(link.exchange, 16, now=link.now, check=link.check, min_valid=16)


def test_unusable_readings_count_like_answers_that_fail_the_check():
    link = TwoClocks([(0.001, 0.001)] * 16)

    def exchange():
        readings = link.exchange()
        return readings if link.calls <= 7 else (math.nan, math.nan)

    with pytest.raises(ValueError, match="only 7 of the 16 .* 9 have unusable readings"):
        measure_offset(exchange, 16, now=link.now, warm_up=0)
    link = TwoClocks([(0.001, 0.001)] * 16)

    def enough():
        readings = link.exchange()
        return readings if link.calls <= 8 else (math.nan, math.nan)

    assert measure_offset(enough, 16, now=link.now, warm_up=0).samples == 8


def test_the_time_the_check_takes_is_not_measured_as_travel_time():
    link = SignedLink([(0.001, 0.001)] * 5)

    def slow_check(answer):
        link.local += 0.050
        return link.check(answer)

    estimate = measure_offset(link.exchange, 4, now=link.now, check=slow_check)
    assert estimate.rtt == pytest.approx(0.002, abs=1e-9)
    assert estimate.offset == pytest.approx(OFFSET, abs=1e-9)


def test_only_a_value_error_of_the_check_drops_an_exchange():
    link = SignedLink([(0.001, 0.001)] * 5)

    def broken(answer):
        raise RuntimeError("bug in the check")

    with pytest.raises(RuntimeError, match="bug in the check"):
        measure_offset(link.exchange, 4, now=link.now, check=broken)
