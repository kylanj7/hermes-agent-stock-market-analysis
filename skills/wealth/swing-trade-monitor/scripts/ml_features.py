"""Built-in feature engineering compatible with BFQR's data_prep.engineer_features.

Barebones version: provides the core features when BFQR is not available.
Uses yfinance column names (Close, High, Low, Open, Volume) instead of
BFQR's Alpaca names (Close/Last, ...).
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

RAW_PRICE_COLS = ["Open", "High", "Low", "Close", "Volume"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features from raw OHLCV.

    All features are backward-looking only (no future leakage).
    Compatible with BFQR's feature set — same column names where applicable.
    """
    df = df.copy()

    # --- Price-derived features ---
    close = df["Close"]

    # Returns (1-bar and multi-bar)
    df["Return_1"] = close.pct_change(1)
    df["Return_5"] = close.pct_change(5)
    df["Return_20"] = close.pct_change(20)

    # Volatility (rolling std of returns)
    vol_20 = df["Return_1"].rolling(20).std()
    vol_60 = df["Return_1"].rolling(60).std()

    # Regime-invariant volatility ratio
    df["Vol_Ratio"] = vol_20 / vol_60.replace(0, np.nan)

    # Moving averages
    df["MA_20"] = close.rolling(20).mean()
    df["MA_60"] = close.rolling(60).mean()

    # Price relative to moving averages (normalized)
    df["Price_vs_MA20"] = (close - df["MA_20"]) / df["MA_20"]
    df["Price_vs_MA60"] = (close - df["MA_60"]) / df["MA_60"]

    # High-low range — ratio to its own MA makes it regime-invariant
    if "High" in df.columns and "Low" in df.columns:
        hl_range = (df["High"] - df["Low"]) / close
        hl_range_ma20 = hl_range.rolling(20).mean()
        df["HL_Range_Ratio"] = hl_range / hl_range_ma20.replace(0, np.nan)

    # --- Volume features ---
    if "Volume" in df.columns:
        df["Volume_MA20"] = df["Volume"].rolling(20).mean()
        df["Volume_Ratio"] = df["Volume"] / df["Volume_MA20"]

        # Average trade size (proxy for institutional activity)
        df["AvgTradeSize"] = df["Volume"] / df["Close"]
        avg_trade_ma20 = df["AvgTradeSize"].rolling(20).mean()
        df["AvgTradeSize_Ratio"] = df["AvgTradeSize"] / avg_trade_ma20.replace(0, np.nan)

    # --- VWAP-based features ---
    if "Volume" in df.columns and "High" in df.columns and "Low" in df.columns:
        # Approximate VWAP from OHLC
        typical_price = (df["High"] + df["Low"] + close) / 3
        df["VWAP"] = (typical_price * df["Volume"]).rolling(20).sum() / df["Volume"].rolling(20).sum()
        df["Price_vs_VWAP"] = (close - df["VWAP"]) / df["VWAP"]

    # --- Trade count proxy ---
    if "Volume" in df.columns:
        # Approximate trade count from volume / typical trade size
        # Use median trade size as proxy
        median_trade = df["Volume"].rolling(20).median() / close.rolling(20).median()
        df["TradeCount"] = df["Volume"] / median_trade.replace(0, np.nan)
        df["TradeCount_MA20"] = df["TradeCount"].rolling(20).mean()
        df["TradeCount_Ratio"] = df["TradeCount"] / df["TradeCount_MA20"].replace(0, np.nan)

    # Drop intermediate columns (keep only ratios and derived features)
    drop_cols = ["MA_20", "MA_60", "Volume_MA20", "AvgTradeSize", "TradeCount", "TradeCount_MA20"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    return df


class DataPreparer:
    """Minimal DataPreparer compatible with BFQR's interface."""

    def __init__(self):
        self.scaler = MinMaxScaler()
        self.is_fitted = False
        self.close_prices = None

    def prepare_data(self, df, fit_scaler=True, add_features=True):
        df_processed = df.copy()

        if add_features:
            df_processed = engineer_features(df_processed)

        df_processed = df_processed.ffill()
        if df_processed.isnull().any().any():
            df_processed = df_processed.bfill()
        df_processed = df_processed.dropna()

        if "Date" in df_processed.columns:
            df_processed = df_processed.drop("Date", axis=1)

        if "Close" in df_processed.columns:
            close_vals = df_processed["Close"].values
            if self.close_prices is None:
                self.close_prices = close_vals
            else:
                self.close_prices = np.concatenate([self.close_prices, close_vals])

        drop_ohlcv = [c for c in RAW_PRICE_COLS if c in df_processed.columns]
        if drop_ohlcv:
            df_processed = df_processed.drop(columns=drop_ohlcv)

        if fit_scaler and not self.is_fitted:
            scaled_data = self.scaler.fit_transform(df_processed)
            self.is_fitted = True
        elif self.is_fitted:
            scaled_data = self.scaler.transform(df_processed)
        else:
            raise ValueError("Scaler must be fitted on training data first")

        return scaled_data, df_processed

    def prepare_temporal_splits(self, df, train_ratio=0.8, val_ratio=0.1):
        n = len(df)
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))

        train_df = df.iloc[:train_end].copy()
        val_df = df.iloc[train_end:val_end].copy()
        test_df = df.iloc[val_end:].copy()

        train_scaled, train_processed = self.prepare_data(train_df, fit_scaler=True)
        val_scaled, val_processed = self.prepare_data(val_df, fit_scaler=False)
        test_scaled, test_processed = self.prepare_data(test_df, fit_scaler=False)

        return (train_scaled, val_scaled, test_scaled,
                train_processed, val_processed, test_processed)

    def inverse_transform(self, scaled_predictions, target_column_idx=0):
        if not self.is_fitted:
            raise ValueError("Scaler must be fitted before inverse transform")
        n_features = len(self.scaler.scale_)
        dummy = np.zeros((len(scaled_predictions), n_features))
        dummy[:, target_column_idx] = scaled_predictions.flatten()
        inverse_dummy = self.scaler.inverse_transform(dummy)
        return inverse_dummy[:, target_column_idx]

    def reset_scaler(self):
        self.scaler = MinMaxScaler()
        self.is_fitted = False
