#!/usr/bin/env python3
"""List US stocks rising premarket, using Yahoo Finance. Read-only: places no trades.

Usage: python3 momentum_scan.py [EXTRA_TICKER ...]
Yahoo does not report premarket volume, so volume must be confirmed after the open.
The universe is Yahoo's screeners (mostly the previous session's active names) plus
any tickers passed in, so a fresh mover can be missed unless it is passed in.
"""
import json
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = "https://query1.finance.yahoo.com"
SCREENS = ["day_gainers", "most_actives", "small_cap_gainers", "growth_technology_stocks",
           "aggressive_small_caps", "most_shorted_stocks", "undervalued_growth_stocks", "day_losers"]
MIN_PRICE, MIN_CAP, MIN_MOVE, MAX_AGE_MIN = 5, 500e6, 3.0, 30


def get(path):
    req = urllib.request.Request(BASE + path, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.load(r)


def utc(ts):
    return time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(ts))


def premarket(symbol):
    path = f"/v8/finance/chart/{urllib.parse.quote(symbol)}?interval=5m&range=1d&includePrePost=true"
    r = get(path)["chart"]["result"][0]
    meta, quote = r["meta"], r["indicators"]["quote"][0]
    if "high" not in quote:  # no trades yet this session
        return None
    pre = meta["currentTradingPeriod"]["pre"]
    bars = [(t, h, c) for t, h, c in zip(r.get("timestamp", []), quote["high"], quote["close"])
            if c and h and pre["start"] <= t < pre["end"]]
    if not bars:
        return None
    # Before the open, regularMarketPrice is the last regular-session close.
    close, last = meta["regularMarketPrice"], bars[-1]
    return {"symbol": symbol, "close": close, "last": last[2], "time": last[0],
            "high": max(b[1] for b in bars), "move": 100 * (last[2] / close - 1)}


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help"):
        sys.exit(__doc__)
    period = get("/v8/finance/chart/SPY?interval=5m&range=1d&includePrePost=true"
                 )["chart"]["result"][0]["meta"]["currentTradingPeriod"]["pre"]
    now = time.time()
    if not period["start"] <= now < period["end"]:
        sys.exit(f"Not premarket now. Yahoo's premarket session: {utc(period['start'])} to {utc(period['end'])}")
    caps, failed = {}, []
    for s in SCREENS:
        try:
            d = get(f"/v1/finance/screener/predefined/saved?scrIds={s}&count=100")
            for q in d["finance"]["result"][0]["quotes"]:
                caps[q["symbol"]] = q.get("marketCap")
        except Exception as e:
            print(f"screener {s} failed: {e}")
    for s in sys.argv[1:]:
        caps.setdefault(s.upper(), None)

    def safe(s):
        try:
            return premarket(s)
        except Exception:
            failed.append(s)
    with ThreadPoolExecutor(6) as pool:
        rows = [r for r in pool.map(safe, caps) if r]
    print(f"{utc(now)}: {len(caps)} stocks checked, {len(rows)} traded premarket, {len(failed)} failed")
    hits = [r for r in rows if r["last"] >= MIN_PRICE and r["move"] >= MIN_MOVE
            and now - r["time"] <= MAX_AGE_MIN * 60
            and (caps[r["symbol"]] is None or caps[r["symbol"]] >= MIN_CAP)]
    for r in sorted(hits, key=lambda r: -r["move"]):
        cap = caps[r["symbol"]]
        cap = f"${cap / 1e9:.1f}bn" if cap else "UNKNOWN, check"
        print(f"\n{r['symbol']} {r['move']:+.1f}%  last {r['last']:.2f} at {utc(r['time'])}  "
              f"prev close {r['close']:.2f}  premarket high {r['high']:.2f}  cap {cap}")
        try:
            for n in get(f"/v1/finance/search?q={urllib.parse.quote(r['symbol'])}&newsCount=5&quotesCount=0")["news"]:
                print(f"  {utc(n['providerPublishTime'])} | {n['publisher']} | {n['title']} | {n['link']}")
        except Exception as e:
            print(f"  news failed: {e}")
    if not hits:
        print("No stock passed the filters.")


if __name__ == "__main__":
    main()
