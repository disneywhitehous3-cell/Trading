#!/usr/bin/env python3
"""After 9:45 ET, check tickers against the 15-minute opening range rules. Places no trades.

Usage: python3 opening_check.py TICKER [TICKER ...] [--date YYYY-MM-DD]
"""
import collections, datetime as dt, statistics as st, sys, time
from zoneinfo import ZoneInfo
from momentum_scan import get

NY, DXB = ZoneInfo("America/New_York"), ZoneInfo("Asia/Dubai")
RISK, CAPITAL = 45, 5000  # $45 leaves about $5 for costs inside a $50 limit


def check(sym, day):
    r = get(f"/v8/finance/chart/{sym}?interval=5m&range=1mo")["chart"]["result"][0]
    q = r["indicators"]["quote"][0]
    days = collections.OrderedDict()
    for t, o, h, l, c, v in zip(r["timestamp"], q["open"], q["high"], q["low"], q["close"], q["volume"]):
        d = dt.datetime.fromtimestamp(t, NY)
        i = (d.hour * 60 + d.minute - 570) // 5
        if None not in (o, h, l, c, v) and 0 <= i < 78:
            days.setdefault(d.date().isoformat(), {})[i] = (o, h, l, c, v, t)
    b = days.get(day, {})
    if not all(i in b for i in range(3)):
        return print(f"{sym}: no complete 9:30-9:45 ET range for {day}; no trade")
    past = [d for d in days if d < day]
    base = [days[d][0][4] for d in past if 0 in days[d]][-14:]
    if len(base) < 10:
        return print(f"{sym}: only {len(base)} earlier sessions, too few to judge volume; no trade")
    prev = days[past[-1]][max(days[past[-1]])][3]
    hi, lo = max(b[i][1] for i in range(3)), min(b[i][2] for i in range(3))
    last = b[max(b)]
    rv, gap, up = b[0][4] / st.mean(base), b[0][0] / prev - 1, last[3] / prev - 1
    stop = 1 - lo / hi
    size = min(RISK / stop, CAPITAL) if stop > 0 else 0
    crossed = next((i for i in sorted(b) if 3 <= i < 24 and b[i][1] > hi), None)
    at = dt.datetime.fromtimestamp(last[5], DXB)
    fails = [m for ok, m in [(gap >= .02, "opened less than 2% up"), (up >= .02, "now less than 2% up"),
                             (rv >= 2, "early volume under 2x normal"), (hi >= 5, "price under $5"),
                             (stop > .001, "range too narrow")] if not ok]
    print(f"{sym} {day}: {'PASS' if not fails else 'FAIL (' + '; '.join(fails) + ')'}\n"
          f"  last {last[3]:.2f}, bar starting {at:%H:%M} Dubai; opened {gap:+.1%}, now {up:+.1%}; first-5-min volume {rv:.1f}x normal\n"
          f"  entry above {hi:.2f}, stop {lo:.2f} ({stop:.1%}), max position ${size:,.0f}"
          + (f"; already broke out in the bar starting {dt.datetime.fromtimestamp(b[crossed][5], DXB):%H:%M} Dubai" if crossed else ""))


if __name__ == "__main__":
    a = sys.argv[1:]
    if not a or a[0] in ("-h", "--help"):
        sys.exit(__doc__)
    day = dt.datetime.now(NY).date().isoformat()
    if "--date" in a:
        k = a.index("--date")
        day = a[k + 1]
        del a[k:k + 2]
    for s in a:
        try:
            check(s.upper(), day)
        except Exception as e:
            print(f"{s}: data failed ({e!r}); no trade")
