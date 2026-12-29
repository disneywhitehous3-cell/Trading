#!/usr/bin/env python3
"""Monthly trend signal for three funds. Read-only: places no trades.

Usage: python3 trend_signal.py [TICKER ...]   (default SPY IEF GLD)
Rule, per fund: at the last close of each month, hold it if it closed above its 200-day average,
else keep that share in cash. Act once at the next open. Prices are dividend-adjusted.
"""
import datetime as dt, sys, time
from zoneinfo import ZoneInfo
import numpy as np
from monthly_system import load

now = dt.datetime.now(ZoneInfo("America/New_York"))
today = now.date().isoformat()
for s in sys.argv[1:] or ["SPY", "IEF", "GLD"]:
    data = load(s, int(time.time()) - 500 * 86400)[1]
    if not data:
        print(f"{s}: NO DATA. Do not act on this fund.")
        continue
    d = [x for x in sorted(data) if x < today or (x == today and now.hour >= 17)]
    C = np.array([data[x][2] for x in d])

    def state(i):
        a = C[i - 199:i + 1].mean()
        return f"{d[i]} close {C[i]:.2f}, 200-day average {a:.2f} ({C[i]/a-1:+.1%}) -> {'HOLD' if C[i] > a else 'CASH'}"
    ends = [i for i in range(len(d) - 1) if d[i][:7] != d[i + 1][:7]]
    if d[-1][:7] < today[:7]:
        ends.append(len(d) - 1)
    print(f"{s}\n  decision in force: {state(ends[-1])}\n  month before:      {state(ends[-2])}\n  latest, info only: {state(len(d) - 1)}")
