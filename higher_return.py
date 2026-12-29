#!/usr/bin/env python3
"""Higher-return monthly strategies, including 2000-2002. Read-only: places no trades.

2x and 3x funds are simulated from daily index-fund returns less financing (T-bill rate) and 0.9% a year,
because the real funds did not exist in 2000. Decide at month-end, trade next close, cost 0.05%.
Cash earns nothing. Parameters are common defaults, not tuned.
"""
import datetime as dt
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from monthly_system import load

SECT = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB"]
T = ["SPY", "QQQ"] + SECT
with ThreadPoolExecutor(6) as p:
    D = dict(p.map(lambda s: load(s, int(dt.datetime(1999, 1, 1).timestamp())), T + ["^IRX", "QLD", "TQQQ", "SSO", "SMH", "MTUM"]))
d = sorted(set.intersection(*(set(D[s]) for s in T)))
N = T + ["SPY2", "QQQ2", "QQQ3"]; K = {s: i for i, s in enumerate(N)}
P = np.array([[D[s][x][2] for s in T] for x in d])
R = np.vstack([np.zeros(len(T)), P[1:] / P[:-1] - 1])
irx, rate = 0., []
for x in d:
    if D["^IRX"] and x in D["^IRX"]:
        irx = D["^IRX"][x][2] / 100
    rate.append(irx)
rate = np.array(rate)
lev = lambda s, m: m * R[:, K[s]] - (m - 1) * rate / 252 - .009 / 252
R = np.column_stack([R, lev("SPY", 2), lev("QQQ", 2), lev("QQQ", 3)])
P = np.cumprod(1 + R, 0)


def w(**k):
    x = np.zeros(len(N))
    for s, v in k.items():
        x[K[s]] = v
    return x


up = lambda i, s: P[i, K[s]] > P[i - 199:i + 1, K[s]].mean()
def trend(sig, hold): return lambda i: w(**{hold: 1}) if up(i, sig) else w()
def sectors(i):
    if not up(i, "SPY"):
        return w()
    return w(**{s: 1 / 3 for s in sorted(SECT, key=lambda s: -P[i, K[s]] / P[i - 252, K[s]])[:3]})
def best(i):
    s = max(("SPY", "QQQ"), key=lambda s: P[i, K[s]] / P[i - 252, K[s]])
    return w(**{s: 1}) if up(i, s) else w()


S = {"Hold SPY": lambda i: w(SPY=1), "SPY trend rule": trend("SPY", "SPY"),
     "Hold QQQ": lambda i: w(QQQ=1), "QQQ trend rule": trend("QQQ", "QQQ"),
     "Stronger of SPY/QQQ, with trend rule": best, "Top 3 sectors, with SPY trend rule": sectors,
     "2x SPY, SPY trend rule": trend("SPY", "SPY2"), "2x QQQ, QQQ trend rule": trend("QQQ", "QQQ2"),
     "3x QQQ, QQQ trend rule": trend("QQQ", "QQQ3"), "Hold 2x QQQ": lambda i: w(QQQ2=1),
     "Half SPY, half QQQ, each with trend rule": lambda i: w(**{s: .5 for s in ("SPY", "QQQ") if up(i, s)})}
b = next(i for i, x in enumerate(d) if x >= "2000-04-01")
print(f"{d[b]} to {d[-1]}\n{'':42}{'yr%':>6}{'maxDD%':>7}{'Sharpe':>7}{'worstY%':>8}   yr% 00-06, 07-13, 14-20, 21-26")
for n, f in S.items():
    first = max(i for i in range(b) if d[i][:7] != d[i + 1][:7])
    cur, nxt, e, eq = f(first), None, 1., []
    for i in range(b, len(d)):
        g = 1 + (cur * R[i]).sum(); e *= g; cur = cur * (1 + R[i]) / g
        if nxt is not None:
            e *= 1 - .0005 * np.abs(nxt - cur).sum(); cur, nxt = nxt, None
        eq.append(e)
        if i + 1 < len(d) and d[i][:7] != d[i + 1][:7]:
            nxt = f(i)
    e, x = np.array(eq), d[b:]
    r = np.diff(np.log(e)); ann = lambda z: 100 * ((z[-1] / z[0]) ** (252 / len(z)) - 1)
    era = lambda lo, hi: e[[i for i, q in enumerate(x) if lo <= q[:4] <= hi]]
    ly = [era(str(q), str(q))[-1] for q in range(2000, 2027)]
    print(f"{n:42}{ann(e):6.1f}{100*(e/np.maximum.accumulate(e)-1).min():7.0f}{r.mean()/r.std()*252**.5:7.2f}{100*min(q/p-1 for p,q in zip([1.]+ly,ly)):8.0f}   "
          + " ".join(f"{ann(era(*z)):6.1f}" for z in (("2000", "2006"), ("2007", "2013"), ("2014", "2020"), ("2021", "2026"))))
print("Check of simulated vs real leveraged funds, yearly return over shared dates:")
for real, sim in (("QLD", "QQQ2"), ("TQQQ", "QQQ3"), ("SSO", "SPY2")):
    if D[real]:
        c = [i for i, x in enumerate(d) if x in D[real]]; y = len(c) / 252
        print(f"  {real} real {100*((D[real][d[c[-1]]][2]/D[real][d[c[0]]][2])**(1/y)-1):.1f}%  simulated {100*((P[c[-1],K[sim]]/P[c[0],K[sim]])**(1/y)-1):.1f}%")
i = len(d) - 1
print("Now", d[i], {s: f"{100*(P[i,K[s]]/P[i-199:i+1,K[s]].mean()-1):+.1f}%" for s in ("SPY", "QQQ")})
