#!/usr/bin/env python3
"""Monthly US momentum system: backtest and live signal. Read-only: places no trades.

Rules, fixed before testing:
  - Last session of each month: take the 150 most-traded stocks in the list (60-day dollar volume, price over $5).
  - Rank by return from 12 months ago to 1 month ago. It must be positive.
  - Hold up to 10, 10% of the account each. Keep a holding while it ranks in the top 20.
  - Only open or keep positions if SPY closed above its 200-day average; otherwise all cash.
  - Trade at the next session's open. Stop 10% below entry; at each month-end raise it to 10% below the
    latest price, never lower it. A stopped stock's money stays in cash until the next month-end.
Costs: 0.075% + $1 on each buy and each sell. $5,000 start, gains reinvested, cash earns nothing.

Usage: python3 monthly_system.py backtest CACHE | signal [CACHE]
"""
import datetime as dt, os, pickle, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from momentum_scan import get
from universe import ETFS, NOW, OLD, STOCKS

SIDE, FEE = .00075, 1.0


def load(s, start):
    for attempt in range(2):
        try:
            r = get(f"/v8/finance/chart/{s}?interval=1d&period1={start}&period2={int(time.time())}")["chart"]["result"][0]
            q, off = r["indicators"]["quote"][0], r["meta"]["gmtoffset"]
            a, out = r["indicators"]["adjclose"][0]["adjclose"], {}
            for t, o, l, c, v, ac in zip(r["timestamp"], q["open"], q["low"], q["close"], q["volume"], a):
                if None in (o, l, c, v, ac) or min(o, l, c, ac) <= 0:
                    continue
                out[dt.datetime.fromtimestamp(t + off, dt.timezone.utc).date().isoformat()] = (o * ac / c, l * ac / c, ac, c * v, c)
            return s, out
        except Exception:
            time.sleep(.5)
    return s, None


def fetch(syms, start, cache=None):
    if cache and os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    with ThreadPoolExecutor(8) as p:
        data = {s: d for s, d in p.map(lambda s: load(s, start), dict.fromkeys(syms)) if d}
    if cache:
        pickle.dump(data, open(cache, "wb"))
    return data


def matrices(data, names):
    dates = sorted(data["SPY"])
    pos = {d: i for i, d in enumerate(dates)}
    names = [n for n in names if n in data]
    m = np.full((5, len(dates), len(names)), np.nan)
    for j, n in enumerate(names):
        for d, row in data[n].items():
            if d in pos:
                m[:, pos[d], j] = row
    spy = np.array([data["SPY"][d][2] for d in dates])
    return dates, names, m, spy


def rank(m, i, top=150):
    _, _, C, DV, RAW = m
    with np.errstate(all="ignore"):
        ok = np.isfinite(C[i]) & np.isfinite(C[i - 21]) & np.isfinite(C[i - 252]) & (RAW[i] > 5)
        cnt = np.isfinite(DV[i - 59:i + 1]).sum(0)
        dv = np.where(ok & (cnt >= 50), np.nansum(DV[i - 59:i + 1], 0), -1)
        r = C[i - 21] / C[i - 252] - 1
    pool = [j for j in np.argsort(-dv)[:top] if dv[j] > 0]
    return [j for j in sorted(pool, key=lambda j: -r[j]) if r[j] > 0], r


def run(dates, names, m, spy, n=10, w=.10, stop=.10, regime=True, top=150, begin="2007-12-01"):
    O, L, C, _, _ = m
    cash, book, eq, trades, target = 5000., {}, [], [], None
    first = next(i for i, d in enumerate(dates) if d >= begin)

    def sell(j, px, i, why):
        nonlocal cash
        u, entry, _, cost0 = book.pop(j)
        cash += u * px * (1 - SIDE) - FEE
        trades.append((dates[i], names[j], (u * px * (1 - SIDE) - FEE - cost0), why, cost0))
    last = C[first - 1].copy()
    for i in range(first, len(dates)):
        if target is not None:  # act on last night's month-end decision
            keep, want = target
            for j in list(book):
                if j not in keep:
                    sell(j, O[i, j] if np.isfinite(O[i, j]) else last[j], i, "rank")
            val = cash + sum(b[0] * (O[i, j] if np.isfinite(O[i, j]) else last[j]) for j, b in book.items())
            for j in want:
                amt = min(val * w, cash - FEE)
                if len(book) >= n or amt < 50:
                    break
                if j not in book and np.isfinite(O[i, j]):
                    book[j] = [amt / (O[i, j] * (1 + SIDE)), O[i, j], O[i, j] * (1 - stop) if stop else 0, amt + FEE]
                    cash -= amt + FEE
            target = None
        for j in list(book):
            if np.isfinite(L[i, j]) and L[i, j] <= book[j][2]:
                sell(j, min(O[i, j], book[j][2]), i, "stop")
        last = np.where(np.isfinite(C[i]), C[i], last)
        eq.append(cash + sum(b[0] * last[j] for j, b in book.items()))
        if i + 1 < len(dates) and dates[i][:7] != dates[i + 1][:7]:
            up = not regime or spy[i] > spy[i - 199:i + 1].mean()
            order = rank(m, i, top)[0] if up else []
            target = (set(order[:2 * n]), order[:n * 2])
            for j, b in book.items():
                if stop:
                    b[2] = max(b[2], last[j] * (1 - stop))
    return dates[first:], np.array(eq), trades


def stats(d, e):
    ret = np.diff(np.log(e))
    yrs = len(ret) / 252
    dd = (e / np.maximum.accumulate(e) - 1).min()
    ends = [i for i in range(len(d)) if i + 1 == len(d) or d[i][:4] != d[i + 1][:4]]
    y = np.array([e[b] / e[a] - 1 for a, b in zip([0] + ends[:-1], ends)])
    era = []
    for lo, hi in (("2008", "2012"), ("2013", "2017"), ("2018", "2022"), ("2023", "2026")):
        k = [i for i, x in enumerate(d) if lo <= x[:4] <= hi]
        era.append(100 * ((e[k[-1]] / e[k[0]]) ** (252 / len(k)) - 1))
    return (f"{100*((e[-1]/e[0])**(1/yrs)-1):6.1f}{100*dd:7.0f}{ret.mean()/ret.std()*252**.5:7.2f}{100*y.min():7.0f}"
            f"{int((y<0).sum()):4}/{len(y)}   " + " ".join(f"{x:6.1f}" for x in era))


def backtest(cache):
    start = int(dt.datetime(2006, 6, 1).timestamp())
    data = fetch(STOCKS + ETFS + ["SPY"], start, cache)
    print(f"{len(data)} symbols loaded. Companies in the 2007 list with no price data (hindsight gap): "
          f"{sum(s not in data for s in OLD)} of {len(OLD)}")
    print(f"{'system':52}{'yr%':>6}{'maxDD%':>7}{'Sharpe':>7}{'worstY':>7}{'down':>6}   yr% 08-12, 13-17, 18-22, 23-26")
    sets = {"2007 companies only": (OLD, 150), "All stocks": (STOCKS, 150), "Industry funds": (ETFS, 30)}
    detail = {}
    for un, (names, top) in sets.items():
        mats = matrices(data, names)
        for label, kw in {"RULES (stop + market filter)": {}, "no stop": {"stop": None}, "no market filter": {"regime": False},
                          "neither": {"stop": None, "regime": False}, "wider 20% stop": {"stop": .2}}.items():
            d, e, t = run(*mats, top=top, **kw)
            print(f"{un + ': ' + label:52}" + stats(d, e))
            if label.startswith("RULES"):
                detail[un] = (e, t)
    dates, _, _, spy = mats
    f = next(i for i, x in enumerate(dates) if x >= "2007-12-01")
    print(f"{'SPY buy and hold':52}" + stats(dates[f:], spy[f:]))
    x, on = [5000.], True
    for i in range(f + 1, len(dates)):
        x.append(x[-1] * (spy[i] / spy[i - 1] if on else 1))
        if i + 1 < len(dates) and dates[i][:7] != dates[i + 1][:7]:
            on = spy[i] > spy[i - 199:i + 1].mean()
    print(f"{'SPY only when above its 200-day average (no costs)':52}" + stats(dates[f:], np.array(x)))
    for un, (e, t) in detail.items():
        p = np.array([a[2] / a[4] for a in t])
        print(f"{un}: {len(t)/19.1:.0f} trades/yr, {100*(p>0).mean():.0f}% win, avg win {100*p[p>0].mean():.1f}%, avg loss "
              f"{100*p[p<=0].mean():.1f}%, worst {100*p.min():.0f}%, stopped {100*np.mean([a[3]=='stop' for a in t]):.0f}%, "
              f"losses beyond 11%: {100*(p<-.11).mean():.0f}% of trades; $5,000 became ${e[-1]:,.0f}")


def signal(cache=None):
    data = fetch(STOCKS + ["SPY"], int(time.time()) - 500 * 86400, cache)
    dates, names, m, spy = matrices(data, STOCKS)
    i = len(dates) - 1
    ny = dt.datetime.now(dt.timezone.utc).astimezone(__import__("zoneinfo").ZoneInfo("America/New_York"))
    if dates[i] == ny.date().isoformat() and ny.hour < 16:
        i -= 1  # today's session is unfinished
    ma = spy[i - 199:i + 1].mean()
    print(f"Data to the close of {dates[i]}; {len(names)} stocks. SPY {spy[i]:.2f} vs 200-day average {ma:.2f}: "
          + ("market filter ON, buying allowed" if spy[i] > ma else "market filter OFF, hold cash"))
    order, r = rank(m, i)
    for k, j in enumerate(order[:20], 1):
        c = m[4][i, j]
        print(f"{k:3} {names[j]:6} close {c:9.2f}  12-1 month {r[j]:+7.0%}  last month {m[2][i,j]/m[2][i-21,j]-1:+6.0%}  "
              f"stop 10% below = {c*.9:.2f}" + ("" if k <= 10 else "  (keep only)"))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["backtest"]:
        backtest(a[1] if len(a) > 1 else None)
    elif a[:1] == ["signal"]:
        signal(a[1] if len(a) > 1 else None)
    else:
        sys.exit(__doc__)
