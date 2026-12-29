#!/usr/bin/env python3
"""Up to 15 years of daily bars: buy-only momentum rules held from one session to 20 days. Places no trades.

Signals use data up to the close; entry is the next open. "Edge" is the return minus the average
return of every stock in the list over the same days, which removes most (not all) hindsight bias
from using today's well-known names. Costs: 0.15% + $2 on a $1,000 position = 0.35% round trip.
"""
import collections, math, os, pickle, statistics as st, sys, time
from concurrent.futures import ThreadPoolExecutor
from backtest import U
from momentum_scan import get

C = .0035


def load(s):
    try:
        r = get(f"/v8/finance/chart/{s}?interval=1d&range=15y")["chart"]["result"][0]
        q, a, off = r["indicators"]["quote"][0], r["indicators"]["adjclose"][0]["adjclose"], r["meta"]["gmtoffset"]
        out = {}
        for t, o, h, l, c, v, ac in zip(r["timestamp"], q["open"], q["high"], q["low"], q["close"], q["volume"], a):
            if None in (o, h, l, c, v, ac) or not c or not o:
                continue
            f = ac / c
            out[time.strftime("%Y-%m-%d", time.gmtime(t + off))] = (o * f, h * f, l * f, ac, v, c)
        return s, out
    except Exception:
        return s, None


def main():
    cache = sys.argv[1] if len(sys.argv) > 1 else ""
    if cache and os.path.exists(cache):
        data = pickle.load(open(cache, "rb"))
    else:
        with ThreadPoolExecutor(6) as p:
            data = {s: d for s, d in p.map(load, dict.fromkeys(U)) if d}
        if cache:
            pickle.dump(data, open(cache, "wb"))
    sig, base = collections.defaultdict(list), collections.defaultdict(list)
    mom = collections.defaultdict(list)
    for s, days in data.items():
        ds = sorted(days)
        b = [days[d] for d in ds]
        for k in range(252, len(b) - 21):
            o, h, l, c, v, raw = b[k]
            pc = b[k - 1][3]
            if raw < 5:
                continue
            fwd = {n: b[k + n][3] / b[k + 1][0] - 1 for n in (1, 5, 20)}
            for n in fwd:
                base[ds[k], n].append(fwd[n])
            base[ds[k], 0].append(c / o - 1)
            gap, rv = o / pc - 1, v / max(1, st.mean(x[4] for x in b[k - 20:k]))
            if .04 <= gap < .5:
                sig["Gap up 4%+: buy open, sell same close", 0].append((ds[k], c / o - 1))
            hits = []
            if .04 <= gap < .5 and rv >= 2 and c > o:
                hits.append("Gap up 4%+ on 2x volume, closed strong")
            if c > max(x[1] for x in b[k - 20:k]) and rv >= 1.5:
                hits.append("New 20-day high on 1.5x volume")
            if c > max(x[1] for x in b[k - 252:k]):
                hits.append("New 52-week high")
            for n in fwd:
                for name in hits:
                    sig[name, n].append((ds[k], fwd[n]))
            if k + 1 < len(ds) and ds[k][:7] != ds[k + 1][:7]:
                mom[ds[k]].append((b[k - 21][3] / b[k - 252][3] - 1, fwd[20]))
    for d, x in mom.items():
        if len(x) >= 50:
            for _, r in sorted(x, reverse=True)[:10]:
                sig["Monthly: top 10 by past-year gain", 20].append((d, r))
    m = {k: st.mean(v) for k, v in base.items()}
    dates = sorted({d for d, _ in base})
    print(f"{len(data)} stocks, signals {dates[0]} to {dates[-1]}, cost {C:.2%}")
    print(f"{'rule':42}{'hold':>6}{'n':>7}{'win%':>5}{'net%':>7}{'edge%':>7}{'t':>6}   edge% by era: to 2016, 17-19, 20-22, 23-26")
    for (name, n), x in sorted(sig.items(), key=lambda z: (z[0][1], z[0][0])):
        e = [(d, r - C - m[d, n]) for d, r in x]
        mu, by = st.mean(a[1] for a in e), collections.defaultdict(float)
        for d, r in e:
            by[d[:7]] += r - mu
        se = math.sqrt(sum(v * v for v in by.values())) / len(e)  # clustered by month
        era = [[r for d, r in e if lo <= d[:4] <= hi] for lo, hi in (("0", "2016"), ("2017", "2019"), ("2020", "2022"), ("2023", "9"))]
        print(f"{name:42}{str(n) + 'd' if n else 'day':>6}{len(x):7}{100*sum(r > C for _, r in x)/len(x):5.0f}"
              f"{100*st.mean(r - C for _, r in x):7.2f}{100*mu:7.2f}{mu/se:6.1f}   " + " ".join(f"{100*st.mean(q):6.2f}" if q else "    --" for q in era))


if __name__ == "__main__":
    main()
