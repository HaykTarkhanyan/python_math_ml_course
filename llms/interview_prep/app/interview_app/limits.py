"""What stops a visitor, a crowd or a careless loop: a request limit and a spending cap."""
import math
import threading
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from datetime import datetime, timezone
from types import SimpleNamespace

from openai import APIStatusError


class Refused(Exception):
    """We say no, on purpose. `code` is for the page, `message` for people."""

    def __init__(self, status, code, message, retry_after=None):
        super().__init__(code)
        self.status = status
        self.code = code
        self.message = message
        self.retry_after = retry_after


class RequestLimit:
    """At most `per_minute` questions in any 60 seconds from one visitor."""

    def __init__(self, per_minute):
        self.per_minute = per_minute
        self.times = defaultdict(deque)     # visitor -> when the last questions came
        self.lock = threading.Lock()

    def check(self, visitor):
        now = time.monotonic()
        with self.lock:
            if len(self.times) > 10_000:    # invented addresses must not fill the RAM
                self.times.clear()
            times = self.times[visitor]
            while times and now - times[0] >= 60:
                times.popleft()
            if len(times) >= self.per_minute:
                wait = math.ceil(60 - (now - times[0]))
                raise Refused(429, "too_many", f"Too many questions. Try again in {wait} seconds.", retry_after=wait)
            times.append(now)


class Budget:
    """A spending cap in dollars per day (UTC). Money is reserved BEFORE a call and corrected after it."""

    def __init__(self, cap, already_spent=0.0):
        self.cap = cap
        self.spent = already_spent
        self.reserved = 0.0                 # calls that are running right now
        self.day = today()
        self.lock = threading.Lock()        # 30 visitors must not all see the same last cent

    @contextmanager
    def paying(self, most):
        """Around one paid call. `most` is set aside before it; the caller writes the real price into bill.cost.

        At the cap this raises before anything is sent. If the call breaks, all of `most` counts as spent: we may have to pay for it.
        """
        self.reserve(most)
        bill = SimpleNamespace(cost=most)
        try:
            yield bill
        except APIStatusError as error:
            if error.status_code < 500:     # refused at the door: nothing was computed
                bill.cost = 0.0
            raise
        finally:
            self.settle(most, bill.cost)

    def reserve(self, dollars):
        with self.lock:
            if self.day != today():
                self.day, self.spent = today(), 0.0
            if self.spent + self.reserved + dollars > self.cap:
                raise Refused(503, "budget", "This demo has used up its money for today. Come back tomorrow.")
            self.reserved += dollars

    def settle(self, reserved, cost):
        with self.lock:
            self.reserved -= reserved
            self.spent += cost


def today():
    return f"{datetime.now(timezone.utc):%Y-%m-%d}"
