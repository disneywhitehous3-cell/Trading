#!/usr/bin/env python3
"""Compare simple monthly fund strategies on common dates. Read-only: places no trades.

Decide at month-end close, trade at next close. Cost 0.05% of the amount traded. Uninvested cash
earns nothing. Dividends included. All parameters are the published defaults, not tuned.
"""
import datetime as dt
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from monthly_system import load

T = ["SPY", "EFA", "IEF", "GLD", "VNQ", "DBC", "SHY", "TLT", "AGG"]
with ThreadPoolExecutor(5) as p:
    D = dict(p.map(lambda s: load(s, int(dt.datetime(2005, 1, 1).timestamp())), T))
d = sorted(set.intersection(*(set(x) for x in D.values())))
P = np.array([[D[s][x][2] for s in T] for x in d]); K = {s: i for i, s in enumerate(T)}
R = np.vstack([np.zeros(len(T)), P[1:] / P[:-1] - 1])


def w(**k):
    x = np.zeros(len(T))
    for s, v in k.items():
        x[K[s]] = v
    return x


def up(i, s): return P[i, K[s]] > P[i - 199:i + 1, K[s]].mean()
def yr(i, s): return P[i, K[s]] / P[i - 252, K[s]] - 1


def dual(i):
    if yr(i, "SPY") > yr(i, "SHY"):
        return w(SPY=1) if yr(i, "SPY") >= yr(i, "EFA") else w(EFA=1)
    return w(AGG=1)


S = {
 "Your rule: SPY or cash": lambda i: w(SPY=1) if up(i, "SPY") else w(),
 "SPY or bonds (AGG) instead of cash": lambda i: w(SPY=1) if up(i, "SPY") else w(AGG=1),
 "Dual momentum: SPY, foreign or bonds": dual,
 "5 funds, each only above 200-day avg": lambda i: w(**{s: .2 for s in ("SPY", "EFA", "IEF", "GLD", "VNQ") if up(i, s)}),
 "3 funds (SPY/IEF/GLD), each above avg": lambda i: w(**{s: 1 / 3 for s in ("SPY", "IEF", "GLD") if up(i, s)}),
 "Fixed thirds: SPY, IEF, GLD": lambda i: w(SPY=1 / 3, IEF=1 / 3, GLD=1 / 3),
 "Fixed 60% SPY, 40% bonds": lambda i: w(SPY=.6, AGG=.4),
 "Hold SPY": lambda i: w(SPY=1),
}
b = next(i for i, x in enumerate(d) if x >= "2007-06-01")
print(f"{d[b]} to {d[-1]}\n{'':39}{'yr%':>6}{'maxDD%':>7}{'Sharpe':>7}{'worstY%':>8}{'trades/yr':>10}   yr% 07-13, 14-20, 21-26   worst fall 21-26")
for n, f in S.items():
    first = max(i for i in range(b) if d[i][:7] != d[i + 1][:7])
    cur, nxt, e, eq, tr = f(first), None, 1., [], 0
    for i in range(b, len(d)):
        g = 1 + (cur * R[i]).sum(); e *= g; cur = cur * (1 + R[i]) / g
        if nxt is not None:
            t = np.abs(nxt - cur); e *= 1 - .0005 * t.sum(); tr += (t > .02).sum(); cur, nxt = nxt, None
        eq.append(e)
        if i + 1 < len(d) and d[i][:7] != d[i + 1][:7]:
            nxt = f(i)
    e, x = np.array(eq), d[b:]
    r = np.diff(np.log(e)); y = len(r) / 252
    dd = lambda z: 100 * (z / np.maximum.accumulate(z) - 1).min()
    def era(lo, hi):
        k = [i for i, q in enumerate(x) if lo <= q[:4] <= hi]; return e[k]
    ann = lambda z: 100 * ((z[-1] / z[0]) ** (252 / len(z)) - 1)
    ye = [era(str(q), str(q)) for q in range(2008, 2027)]
    pr = [era("2007", "2007")[-1]] + [z[-1] for z in ye]
    print(f"{n:39}{ann(e):6.1f}{dd(e):7.0f}{r.mean()/r.std()*252**.5:7.2f}{100*min(q/p-1 for p,q in zip(pr,pr[1:])):8.0f}{tr/y:10.1f}   "
          + " ".join(f"{ann(era(*z)):6.1f}" for z in (("2007", "2013"), ("2014", "2020"), ("2021", "2026"))) + f"{dd(era('2021','2026')):12.0f}")
i = len(d) - 1
print("Now", d[i], {s: f"{100*(P[i,K[s]]/P[i-199:i+1,K[s]].mean()-1):+.1f}%" for s in ("SPY", "IEF", "GLD", "EFA", "VNQ")})
