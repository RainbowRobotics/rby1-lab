# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""How far a remote clock is ahead of the local one, from request and answer times (four-timestamp exchange).

The console and every agent run on their own monotonic clocks, which share neither a zero nor a network time
service. One exchange gives four readings: the local clock when the request left (``t_send_local``) and when the
answer arrived (``t_receive_local``), and the remote clock when the request arrived (``t_receive_remote``) and when
the answer left (``t_send_remote``). With equal travel times both ways,

``offset = ((t_receive_remote - t_send_local) + (t_send_remote - t_receive_local)) / 2``

and the two travel times together are ``rtt = (t_receive_local - t_send_local) - (t_send_remote -
t_receive_remote)``, the round trip without the time the remote side spent on the answer. Unequal travel times
shift the result by at most ``rtt / 2``, so of several exchanges the one with the smallest round trip is the best
one: its offset is the estimate and half its round trip the uncertainty.

Sign convention: the offset is **remote minus local**, so ``remote_time = local_time + offset``. Example: when
the console's clock reads 100.0 s at the instant an agent's clock reads 250.0 s, the offset of that agent is
+150.0 s, and a start the console wants at its 112.0 s is sent to the agent as 262.0 s
(:meth:`ClockEstimate.to_remote`).

The readings of one side must all come from one clock, and the local one must be fine-grained: the console
reads :data:`local_clock` for the exchanges, for the start time it derives from them and for everything it
compares with either.

The remote readings arrive over the network. A reading that somebody changed on the way shifts the offset by as
much as it was changed while the round trip, and with it the uncertainty, stays small; so the remote side signs
its readings, :func:`measure_offset` takes a ``check`` that tells whether an answer is the remote side's own, and
a measurement in which too few answers pass is no measurement.

Standard library only: this module also runs on the operator PC.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

local_clock: Callable[[], float] = time.perf_counter
"""The clock of the measuring side [s]: monotonic, and with a resolution far below a millisecond on every system.
``time.monotonic`` is the same clock on Linux and macOS, but on Windows it advances in steps of about 16 ms before
Python 3.13, which alone would be more than the clock uncertainty a show accepts."""


@dataclass(frozen=True)
class ClockSample:
    """The four clock readings of one exchange [s]."""

    t_send_local: float
    """Local clock when the request left."""
    t_receive_remote: float
    """Remote clock when the request arrived."""
    t_send_remote: float
    """Remote clock when the answer left."""
    t_receive_local: float
    """Local clock when the answer arrived."""


@dataclass(frozen=True)
class ClockEstimate:
    """Offset of a remote clock, from the exchange with the smallest round trip."""

    offset: float
    """Remote clock minus local clock [s]."""
    uncertainty: float
    """Largest error of the offset that unequal travel times can cause: half the round trip of that exchange [s].
    A clock that runs at another rate adds to it with the time since the measurement."""
    rtt: float
    """Round trip of that exchange without the remote side's answering time [s]."""
    samples: int
    """Number of exchanges the estimate was chosen from."""

    def to_remote(self, local_time: float) -> float:
        """The remote clock's reading at the instant the local clock reads ``local_time`` [s]."""
        return local_time + self.offset

    def to_local(self, remote_time: float) -> float:
        """The local clock's reading at the instant the remote clock reads ``remote_time`` [s]."""
        return remote_time - self.offset


def sample_rtt(sample: ClockSample) -> float:
    """Travel time of request and answer together [s]: the round trip without the remote side's answering time."""
    return (sample.t_receive_local - sample.t_send_local) - (sample.t_send_remote - sample.t_receive_remote)


def sample_offset(sample: ClockSample) -> float:
    """Remote clock minus local clock [s], exact when request and answer travelled equally long."""
    return ((sample.t_receive_remote - sample.t_send_local) + (sample.t_send_remote - sample.t_receive_local)) / 2.0


def sample_is_usable(sample: ClockSample) -> bool:
    """Whether an exchange can be measured with: four finite readings, an answer that left the remote side no
    earlier than the request arrived there, and a round trip that is not negative. Readings that break this come
    from a broken clock or a mixed-up answer, and would win the choice of the smallest round trip."""
    readings = (sample.t_send_local, sample.t_receive_remote, sample.t_send_remote, sample.t_receive_local)
    return (
        all(isinstance(value, (int, float)) and math.isfinite(value) for value in readings)
        and sample.t_send_remote >= sample.t_receive_remote
        and sample_rtt(sample) >= 0.0
    )


def estimate_offset(samples: Iterable[ClockSample]) -> ClockEstimate:
    """The estimate from the usable exchange with the smallest round trip (the earliest one among equals).

    Unusable exchanges (:func:`sample_is_usable`) are left out and not counted. Raises ``ValueError`` when no
    usable exchange is left.
    """
    usable = [sample for sample in samples if sample_is_usable(sample)]
    if not usable:
        raise ValueError("no usable clock exchange")
    best = min(usable, key=sample_rtt)
    rtt = sample_rtt(best)
    return ClockEstimate(offset=sample_offset(best), uncertainty=rtt / 2.0, rtt=rtt, samples=len(usable))


class OffsetEstimator:
    """Collects exchanges one at a time and gives the estimate of all of them so far.

    .. code-block:: python

        estimator = OffsetEstimator()
        estimator.add(t_send_local, t_receive_remote, t_send_remote, t_receive_local)
        estimate = estimator.estimate()        # None before the first usable exchange
    """

    def __init__(self):
        self._samples: list[ClockSample] = []
        self.rejected = 0
        """Number of exchanges that were given but could not be used (:func:`sample_is_usable`)."""

    @property
    def count(self) -> int:
        """Number of usable exchanges collected."""
        return len(self._samples)

    def add(self, t_send_local: float, t_receive_remote: float, t_send_remote: float, t_receive_local: float) -> bool:
        """Add one exchange [s]; returns whether it is usable (an unusable one is counted in ``rejected``)."""
        return self.add_sample(ClockSample(t_send_local, t_receive_remote, t_send_remote, t_receive_local))

    def add_sample(self, sample: ClockSample) -> bool:
        """Add one exchange; returns whether it is usable."""
        if not sample_is_usable(sample):
            self.rejected += 1
            return False
        self._samples.append(sample)
        return True

    def estimate(self) -> ClockEstimate | None:
        """The estimate of the exchanges so far, or None without a usable one."""
        return estimate_offset(self._samples) if self._samples else None

    def reset(self) -> None:
        """Forget every exchange, for a new measurement."""
        self._samples.clear()
        self.rejected = 0


def valid_exchanges_needed(count: int) -> int:
    """Number of the ``count`` exchanges of a measurement that must be valid by default: half of them, rounded
    up (8 of 16). Somebody who can spoil single answers on the way must not be able to choose the one exchange
    the estimate is taken from."""
    return (count + 1) // 2


def measure_offset(
    exchange: Callable[[], Any],
    count: int = 16,
    *,
    now: Callable[[], float] = local_clock,
    warm_up: int = 1,
    check: Callable[[Any], tuple[float, float]] | None = None,
    min_valid: int | None = None,
) -> ClockEstimate:
    """Run ``count`` exchanges through ``exchange`` and return their estimate.

    ``exchange()`` performs one request and returns the remote side's answer; the local readings are taken with
    ``now`` (default: :data:`local_clock`) right before and right after the call, so it should do nothing but
    the request. ``check(answer)`` then returns the remote side's two readings ``(t_receive_remote,
    t_send_remote)`` [s], or raises ``ValueError`` for an answer that is not the remote side's own (a missing or
    wrong MAC) or is of another protocol version (see ``show_protocol.check_time_reply``): that exchange is
    dropped. It runs after the second local reading, so the time the check takes is not measured as travel
    time. Without ``check`` the answer is the two readings themselves.

    ``warm_up`` exchanges are run first and thrown away, unchecked: the first request on a connection also
    carries the connection set-up. Whatever ``exchange`` raises ends the measurement and is passed on.
    ``ValueError`` when fewer than ``min_valid`` exchanges are valid, that is passed the check and are usable
    (:func:`sample_is_usable`); the default is :func:`valid_exchanges_needed`.
    """
    if count < 1:
        raise ValueError(f"count must be at least 1, not {count}")
    needed = valid_exchanges_needed(count) if min_valid is None else min_valid
    for _ in range(max(0, warm_up)):
        exchange()
    estimator = OffsetEstimator()
    dropped = 0
    for _ in range(count):
        t_send_local = now()
        answer = exchange()
        t_receive_local = now()
        if check is not None:
            try:
                answer = check(answer)
            except ValueError:
                dropped += 1
                continue
        t_receive_remote, t_send_remote = answer
        estimator.add(t_send_local, t_receive_remote, t_send_remote, t_receive_local)
    estimate = estimator.estimate()
    if estimate is None or estimator.count < needed:
        raise ValueError(
            f"only {estimator.count} of the {count} clock exchanges are valid ({dropped} answers failed the check,"
            f" {estimator.rejected} have unusable readings); a measurement needs {max(1, needed)}"
        )
    return estimate
