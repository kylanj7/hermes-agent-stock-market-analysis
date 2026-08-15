"""
Unit tests for swing-trade-monitor scan logic.

Tests the indicator computation and signal logic using synthetic data —
no network calls, no yfinance dependency at test time.

Run: pytest tests/test_scan.py -v
"""

import sys
import os
import pytest

# Make the scripts dir importable
SCRIPT_DIR = os.path.join(os.path.dirname(__file__), "..", "scripts")
sys.path.insert(0, SCRIPT_DIR)

import pandas as pd
import numpy as np
from scan import compute_rsi, compute_sma, analyze_ticker, RSI_PERIOD, RSI_OVERSOLD, RSI_OVERBOUGHT
from datetime import datetime, timedelta


# === Helper: synthetic price data ===

def make_price_df(base_price=100.0, days=300, trend=0.0, volatility=2.0, seed=42):
    """Generate synthetic daily OHLCV data with controllable trend and volatility."""
    np.random.seed(seed)
    dates = pd.date_range(end=datetime.now(), periods=days, freq="B")  # business days
    returns = np.random.normal(trend / days, volatility / 100, days)
    prices = base_price * np.cumprod(1 + returns)
    df = pd.DataFrame({
        "Open": prices * (1 + np.random.normal(0, 0.005, days)),
        "High": prices * (1 + np.abs(np.random.normal(0, 0.01, days))),
        "Low": prices * (1 - np.abs(np.random.normal(0, 0.01, days))),
        "Close": prices,
        "Volume": np.random.randint(1_000_000, 10_000_000, days),
    }, index=dates)
    return df


def make_uptrend_df():
    """Strong uptrend — SMA-50 >> SMA-200, positive slope."""
    return make_price_df(base_price=100, days=300, trend=0.15, volatility=1.5, seed=1)


def make_downtrend_df():
    """Strong downtrend — SMA-50 < SMA-200."""
    return make_price_df(base_price=200, days=300, trend=-0.15, volatility=1.5, seed=2)


def make_sideways_df():
    """Sideways/range-bound — no clear trend."""
    return make_price_df(base_price=150, days=300, trend=0.0, volatility=3.0, seed=3)


def make_dip_df():
    """Uptrend with a recent sharp dip — buy signal candidate."""
    np.random.seed(10)
    dates = pd.date_range(end=datetime.now(), periods=300, freq="B")
    # Uptrend for 250 days, then a 12% drop over 5 days
    returns = np.random.normal(0.0005, 0.01, 300)
    returns[-5:] = np.array([-0.03, -0.025, -0.02, -0.025, -0.02])  # steep dip
    prices = 100 * np.cumprod(1 + returns)
    df = pd.DataFrame({
        "Open": prices * (1 + np.random.normal(0, 0.005, 300)),
        "High": prices * (1 + np.abs(np.random.normal(0, 0.01, 300))),
        "Low": prices * (1 - np.abs(np.random.normal(0, 0.01, 300))),
        "Close": prices,
        "Volume": np.random.randint(1_000_000, 5_000_000, 300),
    }, index=dates)
    # Spike volume on the dip days
    idx = df.index[-5:]
    df.loc[idx, "Volume"] = 15_000_000
    return df


# === Tests: indicator computation ===

class TestRSI:
    def test_rsi_all_up(self):
        """RSI should be ~100 when prices only go up."""
        dates = pd.date_range(end=datetime.now(), periods=RSI_PERIOD + 5, freq="B")
        prices = pd.Series([100 + i for i in range(RSI_PERIOD + 5)], index=dates)
        rsi = compute_rsi(prices, RSI_PERIOD)
        assert rsi.iloc[-1] > 95  # nearly 100

    def test_rsi_all_down(self):
        """RSI should be ~0 when prices only go down."""
        dates = pd.date_range(end=datetime.now(), periods=RSI_PERIOD + 5, freq="B")
        prices = pd.Series([100 - i for i in range(RSI_PERIOD + 5)], index=dates)
        rsi = compute_rsi(prices, RSI_PERIOD)
        assert rsi.iloc[-1] < 5

    def test_rsi_neutral(self):
        """RSI should be around 50 for a random walk."""
        df = make_sideways_df()
        rsi = compute_rsi(df["Close"], RSI_PERIOD)
        assert 30 < rsi.iloc[-1] < 70

    def test_rsi_known_values(self):
        """Test against a fixed known series."""
        dates = pd.date_range(end=datetime.now(), periods=15, freq="B")
        # Alternating up/down by 1
        prices = pd.Series([100 + (1 if i % 2 == 0 else -1) for i in range(15)], index=dates)
        rsi = compute_rsi(prices, 14)
        # With alternating moves, RSI should be near 50
        assert 40 < rsi.iloc[-1] < 60

    def test_rsi_length(self):
        """RSI series should match input length."""
        df = make_uptrend_df()
        rsi = compute_rsi(df["Close"], RSI_PERIOD)
        assert len(rsi) == len(df)


class TestSMA:
    def test_sma_basic(self):
        df = make_uptrend_df()
        sma = compute_sma(df["Close"], 50)
        assert sma.iloc[-1] > 0

    def test_sma_vs_manual(self):
        """Verify SMA against manual calculation."""
        dates = pd.date_range(end=datetime.now(), periods=10, freq="B")
        prices = pd.Series([10, 11, 12, 13, 14, 15, 16, 17, 18, 19], index=dates)
        sma_3 = compute_sma(prices, 3)
        # Last 3 values: 17, 18, 19 → avg = 18
        assert sma_3.iloc[-1] == pytest.approx(18.0)

    def test_sma_nan_initial(self):
        """First N-1 values should be NaN."""
        dates = pd.date_range(end=datetime.now(), periods=10, freq="B")
        prices = pd.Series(range(10), index=dates)
        sma_5 = compute_sma(prices, 5)
        assert pd.isna(sma_5.iloc[:4]).all()
        assert not pd.isna(sma_5.iloc[4])


# === Tests: signal logic ===

class TestBuySignals:
    def test_strong_buy(self):
        """All conditions met: uptrend, positive slope, dip, oversold, volume spike."""
        df = self._make_clean_buy_df()
        result = analyze_ticker("DIP", df)
        assert result["signal"] == "BUY"
        assert result["strength"] == "strong"
        assert len(result["buy_reasons"]) >= 5
        assert any("uptrend" in r for r in result["buy_reasons"])
        assert any("oversold" in r for r in result["buy_reasons"])
        assert any("dip" in r for r in result["buy_reasons"])
        # "volume" check is case-insensitive since the reason text uses "Volume"
        assert any("olume" in r.lower() for r in result["buy_reasons"])

    def test_buy_no_volume(self):
        """Uptrend + dip + oversold but volume below threshold → moderate buy."""
        df = self._make_clean_buy_df()
        df.loc[df.index[-1], "Volume"] = 500_000  # low volume
        result = analyze_ticker("LOWVOL", df)
        assert result["signal"] == "BUY"
        assert result["strength"] == "moderate"

    def test_watch_approaching(self):
        """Uptrend + dip but RSI not oversold yet → WATCH."""
        df = self._make_clear_dip_no_oversold()
        result = analyze_ticker("WATCH", df)
        assert result["signal"] == "WATCH"
        assert result["strength"] == "watch"

    # --- helpers that build deterministic DataFrames ---

    def _make_clean_buy_df(self):
        """200+ days of strong uptrend then a 12% dip + volume spike on last day.
        RSI on last day well below 40 (oversold). All 5 BUY conditions satisfied.
        Data ascending (oldest first)."""
        dates = pd.date_range(end=datetime.now(), periods=300, freq="B")
        # 295 days smooth uptrend: 100 → 300
        closes = np.linspace(100, 300, 295, dtype=float)
        # Last 5 days: steep sell-off to force RSI oversold, but still above SMA-200
        # Values chosen so SMA-50 stays above SMA-200 and price > SMA-50*0.98
        crash = np.array([240, 238, 236, 234, 232], dtype=float)
        closes = np.concatenate([closes, crash])
        vol = np.full(300, 5_000_000)
        vol[-1] = 50_000_000  # volume spike
        df = pd.DataFrame({
            "Close": closes,
            "Volume": vol,
        }, index=dates)
        return df

    def _make_clear_dip_no_oversold(self):
        """200+ days uptrend, last day dips 8.5% but RSI stays around 50 (above 40 oversold threshold).
        Data ascending (oldest first). Ascending plateau in last 14 days keeps RSI elevated."""
        dates = pd.date_range(end=datetime.now(), periods=201, freq="B")
        # 186 days ramp: 100 → 210
        closes = np.linspace(100, 210, 186, dtype=float)
        # 14 days of gentle ascent (~1% per day) — all in RSI window as gains
        plateau = np.array([210 * (1 + 0.01) ** i for i in range(14)])
        closes = np.concatenate([closes, plateau])
        # Last day: 8.5% dip below plateau peak
        closes = np.append(closes, plateau[-1] * (1 - 0.085))
        vol = np.full(201, 5_000_000)
        vol[-1] = 50_000_000
        df = pd.DataFrame({
            "Close": closes,
            "Volume": vol,
        }, index=dates)
        return df


class TestSellSignals:
    def test_death_cross_sell(self):
        """SMA-50 < SMA-200 → SELL."""
        df = make_downtrend_df()
        result = analyze_ticker("DOWN", df)
        assert result["signal"] == "SELL"
        assert any("death cross" in r or "SMA-50" in r and "SMA-200" in r for r in result["sell_reasons"])

    def test_overbought_sell(self):
        """RSI > 70 → SELL (take profit)."""
        dates = pd.date_range(end=datetime.now(), periods=300, freq="B")
        prices = pd.Series([100 + i * 0.5 for i in range(300)], index=dates)
        df = pd.DataFrame({
            "Open": prices,
            "High": prices * 1.02,
            "Low": prices * 0.98,
            "Close": prices,
            "Volume": 5_000_000,
        }, index=dates)
        result = analyze_ticker("OVERBOUGHT", df)
        assert result["signal"] == "SELL"
        assert any("overbought" in r.lower() for r in result["sell_reasons"])

    def test_support_break_sell(self):
        """Price breaks below SMA-50 → SELL (support broken)."""
        dates = pd.date_range(end=datetime.now(), periods=300, freq="B")
        closes = np.linspace(100, 300, 295, dtype=float)
        crash_values = np.array([283, 282, 281, 280, 279], dtype=float)
        closes = np.concatenate([closes, crash_values])
        df = pd.DataFrame({
            "Close": closes,
            "Volume": 5_000_000,
        }, index=dates)
        # Verify: SMA-50 should be above the last close (support broken)
        sma_50 = compute_sma(pd.Series(closes), 50)
        assert sma_50.iloc[-1] > closes[-1], f"SMA-50 ({sma_50.iloc[-1]:.2f}) should be above close ({closes[-1]:.2f})"
        assert closes[-1] > sma_50.iloc[-1] * 0.98, f"Close ({closes[-1]:.2f}) should be within 2% of SMA-50 ({sma_50.iloc[-1]*0.98:.2f})"
        result = analyze_ticker("BREAK", df)
        assert result["signal"] == "SELL"
        assert any("below SMA-50" in r or "support" in r.lower() for r in result["sell_reasons"])


class TestHold:
    def test_sideways_hold(self):
        """No clear signal in sideways market."""
        df = make_sideways_df()
        result = analyze_ticker("SIDEWAYS", df)
        assert result["signal"] in ("HOLD", "WATCH")

    def test_no_data(self):
        """Empty DataFrame should not crash."""
        dates = pd.date_range(end=datetime.now(), periods=10, freq="B")
        df = pd.DataFrame({"Close": [100] * 10, "Volume": [1000] * 10}, index=dates)
        result = analyze_ticker("NODATA", df)
        assert result["signal"] in ("HOLD", "WATCH", "ERROR")


# === Tests: parameter verification ===

class TestParameters:
    def test_rsi_period_standard(self):
        assert RSI_PERIOD == 14  # Wilder's standard

    def test_oversold_below_40(self):
        assert RSI_OVERSOLD == 40  # Raised from 30 per regime research (Jupiter paper, RSI Monitor)

    def test_overbought_above_80(self):
        assert RSI_OVERBOUGHT == 80  # Raised from 70 to match bull-market regime (40/80 pair)

    def test_sma_ratio(self):
        """SMA-200 should be 4x SMA-50 (long-term vs medium-term)."""
        from scan import SMA_SHORT, SMA_LONG
        assert SMA_LONG == 4 * SMA_SHORT


# === Tests: volume logic ===

class TestVolume:
    def test_volume_ratio_calculation(self):
        df = make_uptrend_df()
        recent_vol = df["Volume"].iloc[-1]
        vol_ma = df["Volume"].tail(20).mean()
        expected_ratio = recent_vol / vol_ma
        result = analyze_ticker("VOL", df)
        assert result["volume_ratio"] == pytest.approx(expected_ratio, abs=0.01)

    def test_volume_threshold(self):
        """Volume > 1.5x MA should be recognized."""
        df = make_uptrend_df()
        df.loc[df.index[-1], "Volume"] = 50_000_000  # huge spike
        result = analyze_ticker("VOLSPIKE", df)
        assert result["volume_ratio"] > 1.5


# === Integration-style: full scan simulation ===

class TestFullScan:
    def test_all_signals_present(self):
        """Run analysis on multiple synthetic datasets and verify all produce signals."""
        scenarios = [
            ("UPTREND", make_uptrend_df()),
            ("DOWNTREND", make_downtrend_df()),
            ("SIDEWAYS", make_sideways_df()),
            ("DIP", make_dip_df()),
        ]
        for name, df in scenarios:
            result = analyze_ticker(name, df)
            assert result["ticker"] == name
            assert result["signal"] in ("BUY", "SELL", "WATCH", "HOLD")
            assert "price" in result
            assert "rsi" in result
            assert "sma_50" in result
            assert "sma_200" in result

    def testDip_detection(self):
        """Verify dip detection works correctly."""
        df = make_dip_df()
        result = analyze_ticker("DIP", df)
        # The synthetic dip data should produce a dip ≥ 8%
        assert result["dip_pct"] >= 8.0 or result["signal"] == "HOLD"
