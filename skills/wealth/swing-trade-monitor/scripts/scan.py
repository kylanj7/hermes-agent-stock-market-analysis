#!/usr/bin/env python3
"""
Swing Trade Scanner — daily technical analysis for a watchlist of stocks.

Uses tried-and-true indicators:
- RSI (14-period, Wilder) — oversold < 40, overbought > 80 (raised from 30/70 per regime research for bull markets)
- SMA-50 vs SMA-200 — trend filter (golden cross / death cross)
- SMA-50 slope — positive slope = uptrend intact
- 20-day high pullback — dip detection (≥8% off high)
- Volume vs 20-day average — conviction confirmation (>1.5x)

Buy signal: SMA-50 > SMA-200 AND SMA-50 slope positive AND price ≥8% off 20d high
            AND RSI < 40 AND volume > 1.5x average
Sell signal: SMA-50 < SMA-200 (death cross) OR RSI > 80 (overbought) OR price
             breaks below SMA-50

With --ml flag: also loads trained xLSTM models and includes 5-day forward
return predictions + fused signal in the report.

Thresholds calibrated from: Jupiter Group (2026) RSI backtest across 100 US stocks
1962-2026, and RSI Monitor practitioner guidance on regime-aware thresholds.
"""

import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

try:
    import yfinance as yf
except ImportError:
    print("ERROR: yfinance not installed. Run: pip install yfinance", file=sys.stderr)
    sys.exit(1)

import pandas as pd
import numpy as np

# === Configuration ===

WATCHLIST = ["NVDA", "AMD", "AVGO", "SMCI", "TSM"]

RSI_PERIOD = 14
RSI_OVERSOLD = 40   # Raised from 30 per regime research: 30/70 are 1970s commodity heuristics;
RSI_OVERBOUGHT = 80  # Raised to 80 to match — bull markets need wider bands (RSI Monitor + Jupiter paper)
SMA_SHORT = 50   # SMA-50 for trend filter
SMA_LONG = 200   # SMA-200 for long-term trend
SMA_SLOPE_DAYS = 20  # lookback for slope calculation
DIP_THRESHOLD_PCT = 8.0  # % drop from 20-day high to trigger dip signal
VOLUME_MA_PERIOD = 20
VOLUME_THRESHOLD_MULT = 1.5  # volume must exceed 1.5x its MA

HISTORY_DAYS = 400  # ~1.5 years of daily data to ensure SMA-200 has enough room

# === ML Configuration ===

ML_DIR = None  # Set when --ml flag used

def _get_ml_dir():
    """Resolve ML model directory relative to this script."""
    global ML_DIR
    if ML_DIR is None:
        ML_DIR = Path(__file__).parent / "ml_models"
    return ML_DIR


# === Data Fetch ===

def fetch_data(ticker: str) -> Optional[pd.DataFrame]:
    """Fetch daily price data for a ticker. Returns DataFrame or None on failure."""
    try:
        stock = yf.Ticker(ticker)
        end_date = datetime.now()
        start_date = end_date - timedelta(days=HISTORY_DAYS + 30)  # padding
        df = stock.history(start=start_date, end=end_date, interval="1d")
        if df.empty or len(df) < SMA_LONG + RSI_PERIOD + 10:
            print(f"  WARNING: {ticker} has insufficient data ({len(df)} rows)", file=sys.stderr)
            return None
        return df
    except Exception as e:
        print(f"  ERROR fetching {ticker}: {e}", file=sys.stderr)
        return None


# === Indicator Computation ===

def compute_rsi(prices: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    """Compute RSI using Wilder's smoothing method."""
    delta = prices.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def compute_sma(prices: pd.Series, window: int) -> pd.Series:
    """Compute Simple Moving Average."""
    return prices.rolling(window=window).mean()


# === Technical Analysis ===

def analyze_ticker(ticker: str, df: pd.DataFrame) -> dict:
    """Run full technical analysis on a ticker's data. Returns signal dict."""
    close = df["Close"]
    volume = df["Volume"]

    # Compute indicators
    rsi = compute_rsi(close, RSI_PERIOD)
    sma_50 = compute_sma(close, SMA_SHORT)
    sma_200 = compute_sma(close, SMA_LONG)
    sma_20 = compute_sma(close, 20)  # for 20-day high reference

    # Latest values
    latest = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else latest

    price = latest["Close"]
    price_prev = prev["Close"]
    price_change_pct = ((price - price_prev) / price_prev) * 100 if price_prev else 0

    rsi_val = rsi.iloc[-1] if not rsi.empty else None
    sma_50_val = sma_50.iloc[-1] if not sma_50.empty else None
    sma_200_val = sma_200.iloc[-1] if not sma_200.empty else None
    sma_20_val = sma_20.iloc[-1] if not sma_20.empty else None

    # 20-day high
    high_20d = close.tail(20).max()
    dip_pct = ((high_20d - price) / high_20d) * 100

    # Volume MA and ratio
    volume_ma = volume.tail(VOLUME_MA_PERIOD).mean()
    volume_ratio = volume.iloc[-1] / volume_ma if volume_ma > 0 else 0

    # SMA-50 slope (20-day change)
    if len(sma_50) >= SMA_SLOPE_DAYS + 1:
        sma_50_slope = sma_50.iloc[-1] - sma_50.iloc[-(SMA_SLOPE_DAYS + 1)]
    else:
        sma_50_slope = 0

    # === Signal Logic (tried-and-true) ===

    buy_reasons = []
    sell_reasons = []
    signal = "HOLD"
    strength = "neutral"

    # Trend filter: SMA-50 > SMA-200
    bullish_trend = sma_50_val is not None and sma_200_val is not None and sma_50_val > sma_200_val
    bearish_trend = sma_50_val is not None and sma_200_val is not None and sma_50_val < sma_200_val

    # SMA-50 slope positive
    slope_positive = sma_50_slope > 0

    # RSI conditions
    rsi_oversold = rsi_val is not None and rsi_val < RSI_OVERSOLD
    rsi_overbought = rsi_val is not None and rsi_val > RSI_OVERBOUGHT

    # Volume confirmation
    volume_significant = volume_ratio >= VOLUME_THRESHOLD_MULT

    # Dip condition
    is_dip = dip_pct >= DIP_THRESHOLD_PCT

    # --- BUY signal ---
    if bullish_trend and slope_positive and is_dip and rsi_oversold and volume_significant:
        signal = "BUY"
        strength = "strong"
        buy_reasons = [
            f"SMA-50 ({sma_50_val:.2f}) > SMA-200 ({sma_200_val:.2f}) — uptrend intact",
            f"SMA-50 slope positive ({sma_50_slope:.2f}) — trend rising",
            f"Price ${price:.2f} is {dip_pct:.1f}% below 20-day high (${high_20d:.2f}) — dip ≥{DIP_THRESHOLD_PCT}%",
            f"RSI({rsi_val:.1f}) < {RSI_OVERSOLD} — oversold",
            f"Volume {volume_ratio:.1f}x average — conviction",
        ]
    elif bullish_trend and slope_positive and is_dip and rsi_oversold:
        signal = "BUY"
        strength = "moderate"
        buy_reasons = [
            f"SMA-50 ({sma_50_val:.2f}) > SMA-200 ({sma_200_val:.2f}) — uptrend intact",
            f"SMA-50 slope positive ({sma_50_slope:.2f}) — trend rising",
            f"Price ${price:.2f} is {dip_pct:.1f}% below 20-day high (${high_20d:.2f}) — dip ≥{DIP_THRESHOLD_PCT}%",
            f"RSI({rsi_val:.1f}) < {RSI_OVERSOLD} — oversold",
            f"Volume {volume_ratio:.1f}x average — below {VOLUME_THRESHOLD_MULT}x threshold (no volume spike)",
        ]
    elif bullish_trend and slope_positive and is_dip:
        signal = "WATCH"
        strength = "watch"
        buy_reasons = [
            f"SMA-50 ({sma_50_val:.2f}) > SMA-200 ({sma_200_val:.2f}) — uptrend intact",
            f"SMA-50 slope positive ({sma_50_slope:.2f}) — trend rising",
            f"Price ${price:.2f} is {dip_pct:.1f}% below 20-day high (${high_20d:.2f}) — dip ≥{DIP_THRESHOLD_PCT}%",
            f"RSI({rsi_val:.1f}) — not oversold yet ({rsi_val:.1f} > {RSI_OVERSOLD})",
        ]

    # --- SELL signal ---
    if bearish_trend or (sma_50_val is not None and sma_200_val is not None and sma_50_val < sma_200_val):
        if signal != "BUY":
            signal = "SELL"
            strength = "strong"
        sell_reasons = [
            f"SMA-50 ({sma_50_val:.2f}) < SMA-200 ({sma_200_val:.2f}) — death cross, trend reversed",
        ]

    if rsi_overbought and signal != "BUY":
        if signal != "SELL":
            signal = "SELL"
            strength = "moderate"
        sell_reasons.append(
            f"RSI({rsi_val:.1f}) > {RSI_OVERBOUGHT} — overbought, take profit"
        )

    # Price breaks below SMA-50
    if sma_50_val is not None and price < sma_50_val and price > sma_50_val * 0.98:
        # Only flag if reasonably close to SMA-50 (within 2%)
        if signal != "BUY":
            if signal != "SELL":
                signal = "SELL"
                strength = "moderate"
            sell_reasons.append(
                f"Price ${price:.2f} broke below SMA-50 ({sma_50_val:.2f}) — support broken"
            )

    # Compile result
    result = {
        "ticker": ticker,
        "price": round(price, 2),
        "price_change_pct": round(price_change_pct, 2),
        "rsi": round(rsi_val, 1) if rsi_val is not None else None,
        "sma_50": round(sma_50_val, 2) if sma_50_val is not None else None,
        "sma_200": round(sma_200_val, 2) if sma_200_val is not None else None,
        "sma_20": round(sma_20_val, 2) if sma_20_val is not None else None,
        "high_20d": round(high_20d, 2),
        "dip_pct": round(dip_pct, 1),
        "volume": int(volume.iloc[-1]),
        "volume_ma": round(volume_ma, 0),
        "volume_ratio": round(volume_ratio, 2),
        "sma_50_slope": round(sma_50_slope, 2),
        "signal": signal,
        "strength": strength,
        "buy_reasons": buy_reasons,
        "sell_reasons": sell_reasons,
        "timestamp": datetime.now().isoformat(),
    }

    return result


# === ML Prediction (optional enhancement) ===

def get_ml_prediction(ticker: str) -> Optional[dict]:
    """Load trained xLSTM model and predict 5-day forward return.

    Returns dict with ml_pred, ml_direction, ml_confidence or None if no model.
    """
    from pathlib import Path
    import torch
    from ml_pipeline import (
        HORIZON, SEQ_LENGTH, DEVICE, HAS_BFQR,
        FallbackLSTM, xLSTM, HIDDEN_SIZE, NUM_LAYERS,
        predict_one, fetch_recent_data, load_model_for_ticker,
    )

    model_dir = _get_ml_dir()
    model_path = model_dir / f"{ticker}.pt"
    config_path = model_dir / f"{ticker}_config.json"
    scaler_path = model_dir / f"{ticker}_scaler.pkl"

    if not model_path.exists():
        return None

    # Fetch recent data (need 500 calendar days for BFQR rolling windows)
    df_recent = fetch_recent_data(ticker, days=500)

    if df_recent is None or len(df_recent) < SEQ_LENGTH + 10:
        return None

    # Load model
    model_state, config, scaler = load_model_for_ticker(ticker, model_dir)
    if model_state is None:
        return None

    input_size = config["input_size"]
    if HAS_BFQR:
        model = xLSTM(input_size=input_size, hidden_size=HIDDEN_SIZE,
                      num_layers=NUM_LAYERS, output_size=1, dropout=0.3)
    else:
        model = FallbackLSTM(input_size=input_size, hidden_size=HIDDEN_SIZE,
                             num_layers=NUM_LAYERS, output_size=1, dropout=0.3)
    model.load_state_dict(model_state)
    model.to(DEVICE)

    # Predict
    pred = predict_one(model, scaler, config["feature_names"], df_recent)

    direction = "BULLISH" if pred > 0.01 else ("BEARISH" if pred < -0.01 else "NEUTRAL")
    confidence = "HIGH" if abs(pred) > 0.03 else ("MEDIUM" if abs(pred) > 0.01 else "LOW")

    return {
        "ml_pred_pct": round(pred * 100, 2),
        "ml_direction": direction,
        "ml_confidence": confidence,
        "ml_horizon_days": HORIZON,
    }


# === Report Formatting ===

def print_report(results: list, ml_results: dict = None) -> None:
    """Print a formatted human-readable report."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    print(f"\n{'='*70}")
    print(f"  SWING TRADE DAILY SCAN — {now}")
    print(f"{'='*70}")
    print(f"  Watchlist: {', '.join(WATCHLIST)}")
    print(f"  Indicators: RSI({RSI_PERIOD}) | SMA-{SMA_SHORT} | SMA-{SMA_LONG} | "
          f"Vol MA({VOLUME_MA_PERIOD}) | Dip ≥{DIP_THRESHOLD_PCT}% | Vol ≥{VOLUME_THRESHOLD_MULT}x")
    if ml_results:
        print(f"  ML: xLSTM {HORIZON}-day forward return prediction (trained per ticker)")
    print(f"{'='*70}\n")

    # Summary counts
    buy_count = sum(1 for r in results if r["signal"] == "BUY")
    sell_count = sum(1 for r in results if r["signal"] == "SELL")
    watch_count = sum(1 for r in results if r["signal"] == "WATCH")
    hold_count = sum(1 for r in results if r["signal"] == "HOLD")

    print(f"  SUMMARY: {buy_count} BUY | {sell_count} SELL | {watch_count} WATCH | {hold_count} HOLD\n")

    for r in results:
        print(f"  --- {r['ticker']} ---")
        if "error" in r:
            print(f"    ERROR: {r['error']}")
            print()
            continue
        print(f"    Price:        ${r['price']:.2f} ({r['price_change_pct']:+.2f}%)")
        if r['rsi'] is not None:
            print(f"    RSI({RSI_PERIOD}):      {r['rsi']:.1f}")
        if r['sma_50'] is not None:
            print(f"    SMA-50:       ${r['sma_50']:.2f}")
        if r['sma_200'] is not None:
            print(f"    SMA-200:      ${r['sma_200']:.2f}")
        print(f"    20d High:     ${r['high_20d']:.2f}")
        print(f"    Dip from 20d: {r['dip_pct']:.1f}%")
        print(f"    Volume:       {r['volume']:,} ({r['volume_ratio']:.1f}x MA)")
        if r['sma_50_slope'] is not None:
            print(f"    SMA-50 Slope: {r['sma_50_slope']:+.2f}")
        print(f"    SIGNAL:       {r['signal']} ({r['strength']})")

        # ML prediction
        if ml_results and r['ticker'] in ml_results:
            ml = ml_results[r['ticker']]
            if ml:
                print(f"    ML Forecast:  {ml['ml_pred_pct']:+.2f}% over {ml['ml_horizon_days']}d → {ml['ml_direction']} ({ml['ml_confidence']})")

                # Fused signal
                fused = r['signal']
                if r['signal'] == "BUY" and ml['ml_pred_pct'] < 0:
                    fused = "WATCH (ML disagrees)"
                elif r['signal'] == "SELL" and ml['ml_pred_pct'] > 0:
                    fused = "WATCH (ML disagrees)"
                elif r['signal'] == "BUY" and ml['ml_pred_pct'] > 0:
                    fused = "STRONG BUY (ML confirms)"
                elif r['signal'] == "SELL" and ml['ml_pred_pct'] < 0:
                    fused = "STRONG SELL (ML confirms)"
                print(f"    Fused:        {fused}")

        if r['buy_reasons']:
            print(f"    BUY reasons:")
            for reason in r['buy_reasons']:
                print(f"      ✓ {reason}")
        if r['sell_reasons']:
            print(f"    SELL reasons:")
            for reason in r['sell_reasons']:
                print(f"      ✗ {reason}")
        print()

    print(f"{'='*70}")
    print()


def export_json(results: list, filepath: str) -> None:
    """Export results as JSON for downstream consumption."""
    output = {
        "scan_time": datetime.now().isoformat(),
        "watchlist": WATCHLIST,
        "parameters": {
            "rsi_period": RSI_PERIOD,
            "rsi_oversold": RSI_OVERSOLD,
            "rsi_overbought": RSI_OVERBOUGHT,
            "sma_short": SMA_SHORT,
            "sma_long": SMA_LONG,
            "dip_threshold_pct": DIP_THRESHOLD_PCT,
            "volume_ma_period": VOLUME_MA_PERIOD,
            "volume_threshold_mult": VOLUME_THRESHOLD_MULT,
        },
        "results": results,
    }
    with open(filepath, "w") as f:
        json.dump(output, f, indent=2)
    print(f"JSON report saved to {filepath}")


def export_text_report(results: list, filepath: str) -> None:
    """Export a plain text report for cron/notification delivery."""
    lines = []
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines.append(f"SWING TRADE DAILY SCAN — {now}")
    lines.append(f"Watchlist: {', '.join(WATCHLIST)}")
    lines.append("")

    buy_count = sum(1 for r in results if r["signal"] == "BUY")
    sell_count = sum(1 for r in results if r["signal"] == "SELL")
    watch_count = sum(1 for r in results if r["signal"] == "WATCH")

    lines.append(f"SUMMARY: {buy_count} BUY | {sell_count} SELL | {watch_count} WATCH")
    lines.append("")

    for r in results:
        lines.append(f"{r['ticker']}: ${r['price']:.2f} | RSI {r['rsi']:.1f} | "
                    f"SMA50 ${r['sma_50']:.2f} | SMA200 ${r['sma_200']:.2f} | "
                    f"Dip {r['dip_pct']:.1f}% | Vol {r['volume_ratio']:.1f}x | "
                    f"→ {r['signal']} ({r['strength']})")
        if r['buy_reasons']:
            for reason in r['buy_reasons']:
                lines.append(f"  BUY: {reason}")
        if r['sell_reasons']:
            for reason in r['sell_reasons']:
                lines.append(f"  SELL: {reason}")
        lines.append("")

    with open(filepath, "w") as f:
        f.write("\n".join(lines))
    print(f"Text report saved to {filepath}")


def main():
    parser = argparse.ArgumentParser(description="Swing Trade Daily Scanner")
    parser.add_argument("--json", action="store_true", help="Output JSON instead of text report")
    parser.add_argument("--output", type=str, help="Save report to file (JSON or text based on --json)")
    parser.add_argument("--tickers", type=str, help="Comma-separated tickers to override watchlist")
    parser.add_argument("--ml", action="store_true",
                        help="Include ML xLSTM predictions (5-day forward return) in report")
    args = parser.parse_args()

    if args.ml:
        from pathlib import Path
        # Set up ML dir relative to this script
        ML_DIR = Path(__file__).parent / "ml_models"

    tickers = WATCHLIST
    if args.tickers:
        tickers = [t.strip() for t in args.tickers.split(",") if t.strip()]

    results = []
    ml_results = {}

    # Fetch ML predictions if requested
    if args.ml:
        print("Loading ML models...", file=sys.stderr)
        for ticker in tickers:
            ml = get_ml_prediction(ticker)
            ml_results[ticker] = ml
            status = f"ML {ml['ml_pred_pct']:+.2f}%" if ml else "no model"
            print(f"  {ticker}: {status}", file=sys.stderr)

    # Run scanner
    for ticker in tickers:
        print(f"Scanning {ticker}...", file=sys.stderr)
        df = fetch_data(ticker)
        if df is not None:
            result = analyze_ticker(ticker, df)
            results.append(result)
        else:
            results.append({
                "ticker": ticker,
                "error": "Failed to fetch data",
                "signal": "ERROR",
            })

    if args.json or args.output and args.output.endswith(".json"):
        if args.output:
            export_json(results, args.output)
        else:
            print(json.dumps(results, indent=2))
    else:
        print_report(results, ml_results if args.ml else None)
        if args.output:
            export_text_report(results, args.output)


if __name__ == "__main__":
    main()
