#!/usr/bin/env python3
"""Compare 1-hour long-only momentum rules on Yahoo 5-minute bars (last ~60 days).

Sizing: $50 risk per trade, position capped at $5,000. Read-only: places no trades.
Limits: short sample, a hand-picked list of liquid stocks, Yahoo data, simulated fills.
If stop and target fall in the same bar, the stop is assumed to come first.
"""
import collections, math, os, pickle, statistics as st, sys, time
from concurrent.futures import ThreadPoolExecutor
from momentum_scan import get

RISK, CAPITAL, HOLD = 50, 5000, 12  # HOLD = 12 five-minute bars
COST = float(sys.argv[2]) if len(sys.argv) > 2 and "monthly" not in sys.argv[0] else 0.0015  # round trip: spread + slippage
FEE = float(sys.argv[3]) if len(sys.argv) > 3 and "monthly" not in sys.argv[0] else 2.0      # round trip, dollars
U = """AAPL MSFT NVDA AMZN META GOOGL TSLA AVGO AMD NFLX PLTR COIN HOOD SOFI MSTR SMCI ARM MU INTC QCOM MRVL
ORCL CRM ADBE NOW SNOW DDOG NET CRWD ZS PANW OKTA MDB SHOP SQ XYZ PYPL AFRM UPST UBER LYFT ABNB DASH RBLX U SNAP
PINS SPOT ROKU DKNG RIVN LCID NIO XPEV LI BABA JD PDD BIDU F GM BA CAT GE DIS NKE SBUX MCD WMT TGT COST HD LOW
JPM BAC C WFC GS MS V MA XOM CVX OXY SLB FCX NEM CLF AA X DAL UAL AAL CCL RCL NCLH PFE MRK LLY MRNA BNTX NVAX
UNH CVS HIMS IONQ RGTI QBTS QUBT RKLB ASTS LUNR ACHR JOBY SOUN BBAI AI PATH TEM CRWV NBIS APLD IREN MARA RIOT CLSK
WULF CIFR HUT OKLO SMR NNE VST CEG BE PLUG FSLR ENPH RUN SEDG CVNA CHWY ETSY EBAY W GME AMC DELL HPQ WDC STX LRCX
AMAT KLAC ASML TSM ON TXN GLW ANET VRT CELH ELF LULU DECK CMG CAVA RDDT DUOL APP TTD TWLO DOCU ZM""".split()


def load(sym):
    try:
        r = get(f"/v8/finance/chart/{sym}?interval=5m&range=60d")["chart"]["result"][0]
        q, off = r["indicators"]["quote"][0], r["meta"]["gmtoffset"]
    except Exception:
        return sym, None
    days = collections.OrderedDict()
    for t, o, h, l, c, v in zip(r["timestamp"], q["open"], q["high"], q["low"], q["close"], q["volume"]):
        if None in (o, h, l, c, v):
            continue
        g = time.gmtime(t + off)
        i = (g.tm_hour * 60 + g.tm_min - 570) // 5
        if 0 <= i < 78:
            days.setdefault(time.strftime("%Y-%m-%d", g), {})[i] = (o, h, l, c, v)
    # Full sessions only, so half days and gaps in the data are excluded.
    return sym, {d: [b[i] for i in range(78)] for d, b in days.items() if len(b) == 78}


def trade(b, i, entry, stop, target_r, hold=HOLD):
    """Enter during bar i at entry. Returns (gross $, notional $, R)."""
    d = entry - stop
    if d <= 0.001 * entry:
        return None
    units = min(RISK / d, CAPITAL / entry)
    tgt, end = entry + target_r * d if target_r else None, min(i + hold, 77)
    px = b[end][3]
    for j in range(i, end + 1):
        o, h, l, c, _ = b[j]
        if l <= stop:
            px = stop if j == i else min(o, stop)
            break
        if tgt and h >= tgt:
            px = tgt if j == i else max(o, tgt)
            break
    return units * (px - entry), units * entry, (px - entry) / d


def orb(b, n, tr):
    hi, lo = max(x[1] for x in b[:n]), min(x[2] for x in b[:n])
    for i in range(n, 24):
        if b[i][1] > hi:
            return trade(b, i, max(b[i][0], hi), lo, tr)


def openbuy(b, tr):
    if b[0][3] > b[0][0]:
        return trade(b, 1, b[1][0], b[0][2], tr)


def vwap(b, tr):
    pv = v = 0
    for i in range(0, 36):
        o, h, l, c, vol = b[i]
        pv += (h + l + c) / 3 * vol
        v += vol
        w = pv / v if v else c
        if i >= 6 and b[i - 1][3] > w and l <= w < c:
            return trade(b, i + 1, b[i + 1][0], l * 0.999, tr)


def late(b, tr):
    if b[65][3] / b[0][0] - 1 >= 0.03:
        e = b[66][0]
        return trade(b, 66, e, e * 0.985, tr)


RULES = {"5-min range breakout": lambda b, t: orb(b, 1, t), "15-min range breakout": lambda b, t: orb(b, 3, t),
         "30-min range breakout": lambda b, t: orb(b, 6, t), "Buy strong open at 9:35": openbuy,
         "Pullback to VWAP": vwap, "Last-hour trend": late}


def main():
    cache = sys.argv[1] if len(sys.argv) > 1 else ""
    if cache and os.path.exists(cache):
        data = pickle.load(open(cache, "rb"))
    else:
        with ThreadPoolExecutor(6) as p:
            data = {s: d for s, d in p.map(load, dict.fromkeys(U)) if d}
        if cache:
            pickle.dump(data, open(cache, "wb"))
    alld = sorted({d for x in data.values() for d in x})
    mid = alld[len(alld) // 2]
    print(f"{len(data)} stocks, {len(alld)} full sessions {alld[0]} to {alld[-1]}; cost {COST:.2%} + ${FEE:.2f} round trip")
    res = collections.defaultdict(list)
    for s, days in data.items():
        ds = list(days)
        for k in range(14, len(ds)):
            b, prev = days[ds[k]], days[ds[k - 1]]
            base = st.mean(days[x][0][4] for x in ds[k - 14:k])
            if b[0][0] < 5 or not base:
                continue
            gap, rv = b[0][0] / prev[77][3] - 1, b[0][4] / base
            groups = ["all"] + (["in play"] if gap >= .02 and rv >= 2 else [])
            for name, f in RULES.items():
                for t in (0, 2):
                    r = f(b, t)
                    if r:
                        for g in groups:
                            res[g, name, t].append((ds[k], r[0], r[0] - r[1] * COST - FEE, r[2], r[1]))
    print("in play = opened 2%+ above prior close with first-5-min volume 2x+ its 14-day average")
    print(f"{'group':8}{'rule':26}{'exit':9}{'n':>6}{'win%':>6}{'gross$':>8}{'net$':>8}{'t':>6}{'1st half':>9}{'2nd half':>9}{'avg size':>9}")
    for (g, n, t), x in sorted(res.items(), key=lambda z: (z[0][0], z[0][2], z[0][1])):
        net = [a[2] for a in x]
        byday = collections.defaultdict(float)
        m = st.mean(net)
        for a in x:
            byday[a[0]] += a[2] - m
        se = math.sqrt(sum(v * v for v in byday.values())) / len(x)  # clustered by day
        h1, h2 = [a[2] for a in x if a[0] < mid], [a[2] for a in x if a[0] >= mid]
        f = lambda h: f"{st.mean(h):9.2f}" if h else "       --"
        print(f"{g:8}{n:26}{'2R/60m' if t else '60m':9}{len(x):6}{100*sum(v>0 for v in net)/len(x):6.0f}"
              f"{st.mean(a[1] for a in x):8.2f}{m:8.2f}{m/se if se else 0:6.1f}{f(h1)}{f(h2)}{st.mean(a[4] for a in x):9.0f}")


if __name__ == "__main__":
    main()
