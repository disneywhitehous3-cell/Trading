#!/usr/bin/env python3
"""Two-year test of one-hour, long-only momentum rules on Yahoo hourly bars. Places no trades.

Same sizing and costs as backtest.py. Hourly bars start 9:30 ET; the last is 30 minutes.
The stock list is today's well-known names, which flatters any buy-only rule (hindsight bias).
"""
import collections, math, os, pickle, statistics as st, sys, time
from concurrent.futures import ThreadPoolExecutor
from backtest import U, RISK, CAPITAL, COST, FEE
from momentum_scan import get


def load(sym):
    try:
        r = get(f"/v8/finance/chart/{sym}?interval=60m&range=730d")["chart"]["result"][0]
    except Exception:
        return sym, None
    q, days = r["indicators"]["quote"][0], {}
    import datetime as dt
    from zoneinfo import ZoneInfo
    ny = ZoneInfo("America/New_York")
    for t, o, h, l, c, v in zip(r["timestamp"], q["open"], q["high"], q["low"], q["close"], q["volume"]):
        if None in (o, h, l, c, v):
            continue
        d = dt.datetime.fromtimestamp(t, ny)
        i, rem = divmod(d.hour * 60 + d.minute - 570, 60)
        if rem == 0 and 0 <= i < 7:
            days.setdefault(d.date().isoformat(), {})[i] = (o, h, l, c, v)
    return sym, {d: [b[i] for i in range(7)] for d, b in sorted(days.items()) if len(b) == 7}


def hour(b, i, stop):
    """Buy the open of bar i, sell its close or at the stop."""
    o, _, l, c, _ = b[i]
    d = o - stop
    if d <= .001 * o:
        return None
    n = min(RISK / d, CAPITAL / o)
    px = stop if l <= stop else c
    return n * (px - o), n * o


def main():
    cache = sys.argv[1] if len(sys.argv) > 1 else ""
    if cache and os.path.exists(cache):
        data = pickle.load(open(cache, "rb"))
    else:
        with ThreadPoolExecutor(6) as p:
            data = {s: d for s, d in p.map(load, dict.fromkeys(U + ["SPY", "QQQ"])) if d}
        if cache:
            pickle.dump(data, open(cache, "wb"))
    spy = data["SPY"]
    res, cand = collections.defaultdict(list), collections.defaultdict(list)

    def add(name, day, r):
        if r:
            res[name].append((day, r[0], r[0] - r[1] * COST - FEE))
    for s, days in data.items():
        ds = list(days)
        for k in range(20, len(ds)):
            d, b, prev = ds[k], days[ds[k]], days[ds[k - 1]]
            past = [days[x] for x in ds[k - 20:k]]
            if b[0][0] < 5 or d not in spy:
                continue
            pc = prev[6][3]
            gap, h1 = b[0][0] / pc - 1, b[0][3] / b[0][0] - 1
            rv = b[0][4] / max(1, st.mean(x[0][4] for x in past))
            rng = b[0][1] - b[0][2]
            m1 = spy[d][0][3] / spy[d][0][0] - 1
            late = b[4][3] / pc - 1
            if s in ("SPY", "QQQ"):
                if h1 > 0:
                    add("SPY/QQQ: up in 1st hour, buy last 30 min", d, hour(b, 6, b[6][0] * .985))
                continue
            low = b[0][2]
            add("Control: any stock, buy 10:30", d, hour(b, 1, b[1][0] * .985))
            if gap >= .02:
                add("Gap up 2%+, buy the open", d, hour(b, 0, b[0][0] * .97))
            strong = gap >= .02 and rv >= 2 and h1 > 0
            if strong:
                add("In play + green 1st hour, buy 10:30", d, hour(b, 1, low))
                if rng and (b[0][3] - low) / rng >= .8:
                    add("  same, closing near 1st-hour high", d, hour(b, 1, low))
                if m1 > 0:
                    add("  same as in play, market also up", d, hour(b, 1, low))
                if gap >= .05:
                    add("  same as in play, gap 5%+", d, hour(b, 1, low))
            if gap >= .02 and rv >= 2 and h1 < 0:
                add("In play but red 1st hour, buy 10:30", d, hour(b, 1, b[1][0] * .97))
            if gap <= -.03 and h1 > 0.01:
                add("Gap down 3%+ then rebound, buy 10:30", d, hour(b, 1, low))
            if rv >= 1.5 and h1 > 0:
                cand[d].append((b[0][3] / pc - 1, s, hour(b, 1, low)))
            hi20 = max(y[1] for x in past for y in x)
            if b[0][3] > hi20 and rv >= 1.5:
                add("New 20-day high on volume, buy 10:30", d, hour(b, 1, low))
            if prev[6][3] / prev[0][0] - 1 >= .05:
                add("Up 5%+ yesterday, buy the open", d, hour(b, 0, b[0][0] * .97))
            if late >= .03:
                add("Up 3%+ by 14:30, hold to 15:30", d, hour(b, 5, b[5][0] * .985))
    for d, c in cand.items():
        for _, _, r in sorted(c, key=lambda x: -x[0])[:3]:
            add("Top 3 of the day by 10:30 (volume 1.5x+)", d, r)
    alld = sorted(spy)
    cuts = [alld[len(alld) * i // 4] for i in (1, 2, 3)]
    print(f"{len(data)} symbols, {len(alld)} sessions {alld[0]} to {alld[-1]}; cost {COST:.2%} + ${FEE:.2f}; quarters split at {cuts}")
    print(f"{'rule':44}{'n':>6}{'win%':>5}{'gross$':>8}{'net$':>7}{'t':>6}   net$ by quarter of the period")
    for n, x in res.items():
        net, m, by = [a[2] for a in x], st.mean(a[2] for a in x), collections.defaultdict(float)
        for a in x:
            by[a[0]] += a[2] - m
        se = math.sqrt(sum(v * v for v in by.values())) / len(x)
        qs = [[a[2] for a in x if sum(a[0] >= c for c in cuts) == i] for i in range(4)]
        print(f"{n:44}{len(x):6}{100*sum(v>0 for v in net)/len(x):5.0f}{st.mean(a[1] for a in x):8.2f}{m:7.2f}{m/se:6.1f}  "
              + " ".join(f"{st.mean(q):7.2f}" if q else "     --" for q in qs))


if __name__ == "__main__":
    main()
