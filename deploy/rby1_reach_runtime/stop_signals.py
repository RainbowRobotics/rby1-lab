# Copyright (c) 2026, kemjensak.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Signals that end a run on the robot: Ctrl-C, a kill request and a closed terminal.

While a run streams commands, SIGINT (Ctrl-C), SIGTERM (``kill``) and SIGHUP (the terminal or the ssh session
closed) all end it the same way: the first one raises :class:`KeyboardInterrupt` where the run is, so its
``finally`` stops the robot and writes the record. Every later signal is swallowed, so a second Ctrl-C cannot cut
the shutdown short. A process that hangs inside a call into the robot's SDK runs the handler only when that call
returns; Ctrl-\\ (SIGQUIT) or ``kill -9`` end it at once, and the robot stops on its command hold times.

A signal that is ignored when the run starts stays ignored (``nohup`` ignores SIGHUP: the run then goes on after
the terminal closes), and a handler that was not installed from Python is left alone. Signals can only be handled
on the main thread; elsewhere nothing is changed.
"""

from __future__ import annotations

import signal
import threading
from types import FrameType

HANDLED_SIGNALS = ("SIGINT", "SIGTERM", "SIGHUP")
"""Names of the signals that end a run; those a platform lacks (SIGHUP on Windows) are skipped."""


class StopSignals:
    """Context manager that turns the first of SIGINT, SIGTERM and SIGHUP into a :class:`KeyboardInterrupt`.

    .. code-block:: python

        with StopSignals() as signals:
            try:
                ...  # stream commands
            finally:
                signals.begin_shutdown()  # from here on every signal is swallowed
                ...  # stop the robot, write the record

    The handler swallows later signals itself instead of switching them to ``SIG_IGN``, so there is no moment in
    which a signal finds the default action (which ends the process without the shutdown).
    """

    def __init__(self):
        self.stopping = False
        """Whether a signal arrived or the shutdown began; signals are swallowed from then on."""
        self._previous: dict[int, object] = {}

    def install(self) -> StopSignals:
        """Install the handler for every handled signal that is not ignored; returns ``self``."""
        if threading.current_thread() is not threading.main_thread():
            return self
        for name in HANDLED_SIGNALS:
            number = getattr(signal, name, None)
            if number is None or number in self._previous:
                continue
            current = signal.getsignal(number)
            # SIG_IGN: nohup asked for the run to outlive the terminal; None: a handler Python cannot restore
            if current is signal.SIG_IGN or current is None:
                continue
            self._previous[number] = signal.signal(number, self._handle)
        return self

    def begin_shutdown(self) -> None:
        """Swallow every signal from now on: the shutdown is under way and must run to its end."""
        self.stopping = True

    def restore(self) -> None:
        """Put back the handlers that were there before :meth:`install`."""
        while self._previous:
            number, handler = self._previous.popitem()
            signal.signal(number, handler)

    def _handle(self, signum: int, frame: FrameType | None) -> None:
        if self.stopping:
            return
        self.stopping = True
        raise KeyboardInterrupt

    def __enter__(self) -> StopSignals:
        return self.install()

    def __exit__(self, *exc_info) -> None:
        self.restore()
