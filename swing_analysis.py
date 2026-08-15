#!/usr/bin/env python3
"""Swing‑trading signal generator.
   Signal = Strong Buy when:
       * price < SMA‑50 (short‑term dip)
       * volume_today > avg_volume_50d * factor (spike)
       * price > SMA‑200 (overall uptrend)
   Otherwise: Hold.
"""
import json, urllib.request, time

def fetch_chart(ticker, days='200d'):
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?range={days}&interval=1d"
    headers = {"User-Agent": "Mozilla/5.0 (compatible; HermesBot/1.0)"}
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=10) as resp:
                return json.loads(resp.read().decode())
        except Exception as e:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))

def sma(values, window):
    if len(values) < window:
        return None
    return sum(values[-window:]) / window

def avg_volume(volumes, window):
    # average of the *previous* window days (exclude today)
    past = volumes[-(window + 1):-1]
    if not past:
        return None, None
    return sum(past) / len(past), volumes[-1]

def analyze(ticker, vol_spike_factor=2.0):
    data = fetch_chart(ticker)
    result = (data.get('chart') or {}).get('result', [None])[0]
    if not result:
        return {"ticker": ticker, "error": 'no result'}
    quote = result.get('indicators', {}).get('quote', [{}])[0]
    closes = quote.get('close', [])
    volumes = quote.get('volume', [])
    # filter out entries where either close or volume is missing
    series = [(c, v) for c, v in zip(closes, volumes) if c is not None and v is not None]
    if len(series) < 200:
        return {"ticker": ticker, "error": f'insufficient data ({len(series)} points)'}
    closes_clean = [c for c, _ in series]
    vols_clean = [v for _, v in series]

    price_today = closes_clean[-1]
    sma50 = sma(closes_clean, 50)
    sma200 = sma(closes_clean, 200)
    avg_vol_50d, latest_vol = avg_volume(vols_clean, 50)

    signal = 'Hold'
    # strong up‑trend guard + dip below SMA‑50 + volume spike
    if (
        sma50 is not None and sma200 is not None and avg_vol_50d is not None and
        price_today < sma50 and                # dip
        price_today > sma200 and               # overall uptrend
        latest_vol > avg_vol_50d * vol_spike_factor  # volume spike
    ):
        signal = 'Strong Buy (dip + volume spike in uptrend)'
    return {
        "ticker": ticker,
        "price": round(price_today, 4),
        "sma50": round(sma50, 4) if sma50 else None,
        "sma200": round(sma200, 4) if sma200 else None,
        "avg_vol_50d": int(avg_vol_50d) if avg_vol_50d else None,
        "latest_vol": int(latest_vol) if latest_vol else None,
        "signal": signal
    }

if __name__ == '__main__':
    symbols = ['AAPL', 'MSFT', 'GOOGL', 'META', 'AMZN']
    report = [analyze(sym) for sym in symbols]
    print(json.dumps(report, indent=2))
