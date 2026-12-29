#!/usr/bin/env python3
"""Index trend rule: at each month-end hold the fund if it closed above its N-day average, else cash.

Trades at the next open. Costs 0.05% + $1 a side on $5,000. Cash earns nothing. Read-only.
"""
import datetime as dt, sys
import numpy as np
from monthly_system import load


def sim(d, O, C, n, lo, hi, rule=True):
    i0 = next(i for i, x in enumerate(d) if x >= lo)
    cash, u, eq, dd, trades, entry = 5000., 0., [], [], [], 0
    want = (not rule) or C[i0 - 1] > C[i0 - n:i0].mean()
    for i in range(i0, len(d)):
        if d[i] > hi:
            break
        if want and not u:
            u, entry, cash = (cash - 1) * .9995 / O[i], cash, 0.
        elif not want and u:
            cash, u = u * O[i] * .9995 - 1, 0.
            trades.append(cash / entry - 1)
        eq.append(cash + u * C[i]); dd.append(d[i])
        if rule and i + 1 < len(d) and d[i][:7] != d[i + 1][:7]:
            want = C[i] > C[i - n + 1:i + 1].mean()
    e = np.array(eq); r = np.diff(np.log(e)); y = len(r) / 252
    return (f"{100*((e[-1]/e[0])**(1/y)-1):6.1f}{100*(e/np.maximum.accumulate(e)-1).min():7.0f}{r.mean()/r.std()*252**.5:7.2f}"
            f"  ${e[-1]:>8,.0f}" + (f"  {len(trades)/y:4.1f} exits/yr, {sum(t<0 for t in trades)}/{len(trades)} lost, worst {100*min(trades):.0f}%, avg loss {100*np.mean([t for t in trades if t<0]):.1f}%" if trades else ""))


for s in ("SPY", "QQQ"):
    data = load(s, int(dt.datetime(1993, 1, 1).timestamp()))[1]
    d = sorted(data); O = np.array([data[x][0] for x in d]); C = np.array([data[x][2] for x in d])
    print(f"\n{s} from {d[0]} to {d[-1]}   yr%  maxDD% Sharpe  $5,000 became")
    first = d[260]
    for lo, hi in ((first, "2007-11-30"), ("2007-12-01", "2026-12-31"), (first, "2026-12-31")):
        print(f" {lo} to {hi}")
        print(f"  {'buy and hold':14}" + sim(d, O, C, 200, lo, hi, False))
        for n in (100, 150, 200, 250):
            print(f"  {str(n)+'-day rule':14}" + sim(d, O, C, n, lo, hi))
