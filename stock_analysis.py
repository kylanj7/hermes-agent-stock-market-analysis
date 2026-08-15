#!/usr/bin/env python3
"""Simple stock data fetcher using Yahoo Finance chart API.
Usage: python3 stock_analysis.py TICKER
Outputs a small JSON summary with latest close price and % change over the past month.
"""
import sys, json, urllib.request, time

def fetch(ticker: str, retries=3, backoff=2):
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range=1mo\u0026interval=1d"
    headers = {"User-Agent": "Mozilla/5.0 (compatible; HermesBot/1.0)"}
    data = ''
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req) as resp:
                data = resp.read().decode()
            break
        except Exception as e:
            if attempt == retries:
                return {"error": f"Failed to fetch after {retries} attempts: {e}"}
            time.sleep(backoff * attempt)
    try:
        j = json.loads(data)
        result = (j.get("chart", {}) or {}).get("result", [None])[0]
        if not result:
            return {"error": "No chart data returned"}
        timestamps = result.get("timestamp", [])
        closes = result.get("indicators", {}).get("quote", [{}])[0].get("close", [])
        series = [(t, p) for t, p in zip(timestamps, closes) if p is not None]
        if not series:
            return {"error": "No price points found"}
        first_price = series[0][1]
        last_price = series[-1][1]
        change_pct = ((last_price - first_price) / first_price) * 100 if first_price else None
        return {
            "ticker": ticker.upper(),
            "start_timestamp": series[0][0],
            "end_timestamp": series[-1][0],
            "first_close": round(first_price, 4),
            "last_close": round(last_price, 4),
            "change_pct": round(change_pct, 2) if change_pct is not None else None,
        }
    except Exception as e:
        return {"error": f"Parsing error: {e}"}

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(json.dumps({"error": "Ticker symbol required as argument"}))
        sys.exit(1)
    ticker = sys.argv[1]
    result = fetch(ticker)
    print(json.dumps(result, indent=2))
