#!/usr/bin/env python3
"""Monthly SPY trend signal. Read-only: places no trades.

Rule: at the last close of each month, hold SPY if it closed above its 200-day average, else hold cash.
Act once, at the next session's open. Ignore everything in between. Prices are dividend-adjusted.
"""
import datetime as dt, time
from zoneinfo import ZoneInfo
import numpy as np
from monthly_system import load

data = load("SPY", int(time.time()) - 500 * 86400)[1]
if not data:
    raise SystemExit("No data from Yahoo. No signal: do not act.")
now = dt.datetime.now(ZoneInfo("America/New_York"))
today = now.date().isoformat()
d = [x for x in sorted(data) if x < today or (x == today and now.hour >= 17)]
C = np.array([data[x][2] for x in d])


def state(i):
    a = C[i - 199:i + 1].mean()
    return f"{d[i]}: close {C[i]:.2f}, 200-day average {a:.2f} ({C[i]/a-1:+.1%}) -> " + ("HOLD SPY" if C[i] > a else "HOLD CASH")


this_month = today[:7]
month_ends = [i for i in range(len(d) - 1) if d[i][:7] != d[i + 1][:7]]
if d[-1][:7] < this_month:
    month_ends.append(len(d) - 1)
print("Decision in force, from the last completed month-end:")
print("  " + state(month_ends[-1]))
print("Month-end before that:")
print("  " + state(month_ends[-2]))
print("Latest close, for information only (not a signal unless it is the month's last session):")
print("  " + state(len(d) - 1))
