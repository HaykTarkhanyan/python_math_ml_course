"""What stops a person, a crowd or a careless loop: a request limit and a spending cap."""
import hashlib
import math
import threading
import time
from collections import defaultdict, deque
from contextlib import contextmanager

from openai import APIStatusError

from interview_app import config


class Refused(Exception):
    """We say no, on purpose. `code` is for the page, `message` for people."""

    def __init__(self, status, code, message, retry_after=None):
        super().__init__(code)
        self.status = status
        self.code = code
        self.message = message
        self.retry_after = retry_after


class RequestLimit:
    """At most `per_minute` requests in any 60 seconds from one person."""

    def __init__(self, per_minute):
        self.per_minute = per_minute
        self.times = defaultdict(deque)     # person -> when the last requests came
        self.lock = threading.Lock()

    def check(self, person):
        now = time.monotonic()
        with self.lock:
            if len(self.times) > 10_000:    # it lives in the RAM, and must not fill it
                self.times.clear()
            times = self.times[person]
            while times and now - times[0] >= 60:
                times.popleft()
            if len(times) >= self.per_minute:
                wait = math.ceil(60 - (now - times[0]))
                raise Refused(429, "too_many", f"Too many requests. Try again in {wait} seconds.", retry_after=wait)
            times.append(now)


class Budget:
    """Two spending caps in dollars: everybody together per day, and each person per month (both UTC).

    The money is set aside BEFORE a call and corrected after it. It is counted in the database and not in the RAM, because a free host
    restarts the app many times a day, and with every restart a cap in the RAM would begin again from zero.
    """

    def __init__(self, database, daily, monthly):
        self.database = database
        self.daily = daily
        self.monthly = monthly

    def left(self, user):
        """Dollars this person can still spend this month."""
        _, this_month = self.database.spent(payer(user))
        return max(0.0, self.monthly - this_month)

    def set_aside(self, user, what, most, interview_id=None):
        """Raises before anything is sent if there is not enough money left."""
        def allowed(today, this_month):
            if this_month + most > self.monthly:
                raise Refused(402, "allowance", "You have used up your money for this month. Write to the owner of the app.")
            if today + most > self.daily:
                raise Refused(503, "budget", "This app has used up its money for today. Come back tomorrow.")

        return Bill(self.database, self.database.set_aside(payer(user), what, most, allowed, interview_id), most)

    @contextmanager
    def paying(self, user, what, interview_id=None):
        """Around one paid call. The caller writes the real price into bill.cost. If the call breaks, all of it counts as spent."""
        bill = self.set_aside(user, what, config.MAX_COST[what], interview_id)
        try:
            yield bill
        except APIStatusError as error:
            if error.status_code < 500:     # refused at the door: nothing was computed
                bill.cost = 0.0
            raise
        finally:
            bill.settle()


class Bill:
    def __init__(self, database, cost_id, most):
        self.database, self.id = database, cost_id
        self.most = self.cost = most

    def so_far(self, cost):
        """A long call tells its price while it runs. Kept at once, so that a restart cannot lose it."""
        self.cost = cost
        self.database.set_cost(self.id, cost, running=True)

    def settle(self):
        self.database.set_cost(self.id, self.cost, running=False)


def payer(user):
    """Who pays, without a name. The same person after deleting the account and signing in again is the same payer."""
    return hashlib.sha256(user["google_id"].encode()).hexdigest()
