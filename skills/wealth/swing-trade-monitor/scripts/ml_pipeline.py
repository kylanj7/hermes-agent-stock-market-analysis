#!/usr/bin/env python3
"""
Swing Trade ML Pipeline — trains xLSTM models one ticker at a time,
predicts forward returns, and fuses with scanner signals.

Architecture: dual-signal system
  Layer 1: Rule-based scanner (RSI/SMA/volume) — risk governor, gatekeeper
  Layer 2: ML prediction overlay (xLSTM) — conviction adjuster

Design philosophy:
  Technical analysis = framework you understand, can reason about, trust
  ML                 = edge beyond manual specification, catches what rules miss
  Fusion             = rules stay in charge; ML adjusts conviction up/down

  A BUY from rules + positive ML prediction  → strong BUY
  A BUY from rules + negative ML prediction  → downgrade to WATCH
  A SELL from rules + ML confirms decline    → strong SELL
  A SELL from rules + ML disagrees           → stay WATCH

Training: one ticker at a time, weekly retrain cycle.
Uses BFQR's xLSTM + data_prep feature engineering (proven architecture).
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler

# ---------------------------------------------------------------------------
# Try to import BFQR components
# ---------------------------------------------------------------------------
BFQR_DIR = Path.home() / "Coding/Brute-Force-Quantitative-Research"
ML_DIR = Path(__file__).parent
MODEL_DIR = ML_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

WATCHLIST = ["NVDA", "AMD", "AVGO", "SMCI", "TSM"]
SEQ_LENGTH = 30
HORIZON = 5
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
BATCH_SIZE = 32
EPOCHS = 50
PATIENCE = 5
HIDDEN_SIZE = 128
NUM_LAYERS = 2
LEARNING_RATE = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

HAS_BFQR = False
if BFQR_DIR.exists():
    sys.path.insert(0, str(BFQR_DIR))
    try:
        from data_prep import engineer_features, DataPreparer
        from model import xLSTM
        HAS_BFQR = True
        print("Using BFQR data_prep + xLSTM model")
    except ImportError as e:
        print(f"BFQR import failed ({e}) - using built-in fallback")
else:
    print(f"BFQR directory not found at {BFQR_DIR} - using built-in fallback")

# ---------------------------------------------------------------------------
# Built-in fallback feature engineering (when BFQR not available)
# ---------------------------------------------------------------------------

def builtin_features(df: pd.DataFrame) -> pd.DataFrame:
    """Feature engineering compatible with BFQR's approach - yfinance column names."""
    df = df.copy()
    close = df["Close"]
    high = df.get("High", close)
    low = df.get("Low", close)
    volume = df.get("Volume", pd.Series(1.0, index=df.index))

    df["Return_1"] = close.pct_change(1)
    df["Return_5"] = close.pct_change(5)
    df["Return_20"] = close.pct_change(20)

    vol_20 = df["Return_1"].rolling(20).std()
    vol_60 = df["Return_1"].rolling(60).std()
    df["Vol_Ratio"] = vol_20 / vol_60.replace(0, np.nan)

    df["MA_20"] = close.rolling(20).mean()
    df["MA_60"] = close.rolling(60).mean()
    df["Price_vs_MA20"] = (close - df["MA_20"]) / df["MA_20"]
    df["Price_vs_MA60"] = (close - df["MA_60"]) / df["MA_60"]

    hl_range = (high - low) / close
    hl_ma20 = hl_range.rolling(20).mean()
    df["HL_Range_Ratio"] = hl_range / hl_ma20.replace(0, np.nan)

    df["Volume_MA20"] = volume.rolling(20).mean()
    df["Volume_Ratio"] = volume / df["Volume_MA20"]

    df["VWAP"] = (close * volume).rolling(20).sum() / volume.rolling(20).sum()
    df["Price_vs_VWAP"] = (close - df["VWAP"]) / df["VWAP"]

    drop = ["MA_20", "MA_60", "Volume_MA20"]
    df.drop(columns=[c for c in drop if c in df.columns], inplace=True, errors="ignore")
    return df


def _make_sequences(X, y, seq_length):
    n = len(X)
    if n < seq_length:
        return np.array([]), np.array([])
    X_seq, y_seq = [], []
    for i in range(n - seq_length):
        X_seq.append(X[i:i + seq_length])
        y_seq.append(y[i + seq_length - 1])
    return np.array(X_seq), np.array(y_seq)


# ---------------------------------------------------------------------------
# Data preparation (one ticker)
# ---------------------------------------------------------------------------

def prepare_ticker(ticker: str, years: float = 5.0):
    """Fetch data, engineer features, create sequences. Returns dict or None."""
    end = datetime.now()
    start = end - timedelta(days=int(years * 365 + 90))

    print(f"  Fetching {ticker} ({start.date()} -> {end.date()})... ", end="", flush=True)
    try:
        raw = yf.download(ticker, start=start, end=end, interval="1d",
                          progress=False, threads=False)
    except Exception as e:
        print(f"FAILED: {e}")
        return None

    if raw.empty:
        print("No data")
        return None

    if isinstance(raw.columns, pd.MultiIndex):
        df = raw.iloc[:, :5].copy()
        df.columns = ["Open", "High", "Low", "Close", "Volume"]
    else:
        df = raw.copy()
        rename_map = {}
        for col in df.columns:
            cl = str(col).lower()
            if "open" in cl: rename_map[col] = "Open"
            elif "high" in cl: rename_map[col] = "High"
            elif "low" in cl: rename_map[col] = "Low"
            elif "close" in cl and "adj" not in cl: rename_map[col] = "Close"
            elif "volume" in cl: rename_map[col] = "Volume"
        if rename_map:
            df = df.rename(columns=rename_map).copy()
        else:
            df = df.copy()
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()

    print(f"got {len(df)} bars")

    if HAS_BFQR:
        df_feat = engineer_features(df.rename(columns={"Close": "Close/Last"}))
        df_feat = df_feat.rename(columns={"Close/Last": "Close"})
    else:
        df_feat = builtin_features(df)

    df_feat["Target"] = df_feat["Close"].shift(-HORIZON) / df_feat["Close"] - 1
    df_feat = df_feat.dropna()

    drop_raw = ["Open", "High", "Low", "Close", "Volume"]
    feature_df = df_feat.drop(columns=[c for c in drop_raw if c in df_feat.columns])

    feature_names = [c for c in feature_df.columns if c != "Target"]

    scaler = MinMaxScaler()
    X_all = scaler.fit_transform(feature_df[feature_names].values)
    y_all = feature_df["Target"].values

    n = len(X_all)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * (TRAIN_RATIO + VAL_RATIO))

    X_train, y_train = X_all[:n_train], y_all[:n_train]
    X_val, y_val = X_all[n_train:n_val], y_all[n_train:n_val]
    X_test, y_test = X_all[n_val:], y_all[n_val:]

    X_train_s, y_train_s = _make_sequences(X_train, y_train, SEQ_LENGTH)
    X_val_s, y_val_s = _make_sequences(X_val, y_val, SEQ_LENGTH)
    X_test_s, y_test_s = _make_sequences(X_test, y_test, SEQ_LENGTH)

    if len(X_train_s) == 0:
        print("  Not enough data for sequences")
        return None

    X_train_t = torch.FloatTensor(X_train_s).to(DEVICE)
    y_train_t = torch.FloatTensor(y_train_s).unsqueeze(1).to(DEVICE)
    X_val_t = torch.FloatTensor(X_val_s).to(DEVICE)
    y_val_t = torch.FloatTensor(y_val_s).unsqueeze(1).to(DEVICE)
    X_test_t = torch.FloatTensor(X_test_s).to(DEVICE)
    y_test_t = torch.FloatTensor(y_test_s).unsqueeze(1).to(DEVICE)

    close_arr = df_feat["Close"].values
    close_prices = close_arr[n_train + SEQ_LENGTH:]

    print(f"  Train: {len(X_train_s)} | Val: {len(X_val_s)} | Test: {len(X_test_s)} | "
          f"Features: {len(feature_names)}")

    return {
        "X_train": X_train_t, "y_train": y_train_t,
        "X_val": X_val_t, "y_val": y_val_t,
        "X_test": X_test_t, "y_test": y_test_t,
        "feature_names": feature_names,
        "close_prices": close_prices,
        "scaler": scaler,
        "df_feat": df_feat,
    }


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class SimpleLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=dropout)
        self.norm = nn.LayerNorm(hidden_size)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, output_size),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.norm(out[:, -1, :])
        return self.fc(out)


FallbackLSTM = SimpleLSTM


def build_model(input_size: int):
    if HAS_BFQR:
        print(f"  Using BFQR xLSTM (input_size={input_size})")
        model = xLSTM(input_size=input_size, hidden_size=HIDDEN_SIZE,
                      num_layers=NUM_LAYERS, output_size=1, dropout=0.3)
    else:
        print(f"  Using SimpleLSTM (input_size={input_size})")
        model = SimpleLSTM(input_size=input_size, hidden_size=HIDDEN_SIZE,
                           num_layers=NUM_LAYERS, output_size=1, dropout=0.3)
    return model.to(DEVICE)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_model(model, data):
    train_loader = DataLoader(TensorDataset(data["X_train"], data["y_train"]),
                              batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TensorDataset(data["X_val"], data["y_val"]),
                            batch_size=BATCH_SIZE)

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
                                                            factor=0.5, patience=3)

    best_val_loss = float('inf')
    best_state = None
    patience_counter = 0
    train_losses, val_losses = [], []

    print(f"  Training for up to {EPOCHS} epochs (patience={PATIENCE})...")

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        for bx, by in train_loader:
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()

        avg_train = train_loss / len(train_loader)
        train_losses.append(avg_train)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for bx, by in val_loader:
                out = model(bx)
                val_loss += criterion(out, by).item()
        avg_val = val_loss / len(val_loader)
        val_losses.append(avg_val)

        scheduler.step(avg_val)

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
            print(f"  Epoch {epoch+1:3d}: train={avg_train:.6f} val={avg_val:.6f} *best*")
        else:
            patience_counter += 1
            if (epoch + 1) % 10 == 0 or patience_counter >= patience:
                print(f"  Epoch {epoch+1:3d}: train={avg_train:.6f} val={avg_val:.6f} "
                      f"(patience {patience_counter}/{patience})")
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break

    if best_state:
        model.load_state_dict(best_state)

    model.eval()
    test_loader = DataLoader(TensorDataset(data["X_test"], data["y_test"]),
                             batch_size=BATCH_SIZE)
    preds, actuals = [], []
    with torch.no_grad():
        for bx, by in test_loader:
            out = model(bx)
            preds.append(out.cpu().numpy())
            actuals.append(by.cpu().numpy())
    preds = np.concatenate(preds).flatten()
    actuals = np.concatenate(actuals).flatten()

    dir_acc = np.mean(np.sign(preds) == np.sign(actuals)) * 100
    corr = np.corrcoef(preds, actuals)[0, 1]

    print(f"  Test: dir_acc={dir_acc:.1f}% | corr={corr:.3f} | best_val_loss={best_val_loss:.6f}")

    return {
        "model_state": best_state if best_state else model.state_dict(),
        "dir_acc": dir_acc,
        "corr": corr,
        "best_val_loss": best_val_loss,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "scaler": data["scaler"],
        "feature_names": data["feature_names"],
    }


# ---------------------------------------------------------------------------
# Live prediction
# ---------------------------------------------------------------------------

def predict_one(model, scaler, feature_names, recent_df: pd.DataFrame) -> float:
    """Predict next HORIZON-day return from most recent SEQ_LENGTH days."""
    if len(recent_df) < 60:
        return 0.0

    window = recent_df.copy()

    if HAS_BFQR:
        window_bfqr = window.rename(columns={"Close": "Close/Last"})
        window_feat = engineer_features(window_bfqr).rename(columns={"Close/Last": "Close"})
    else:
        window_feat = builtin_features(window)

    drop_raw = ["Open", "High", "Low", "Close", "Volume", "Target"]
    window_feat = window_feat.drop(columns=[c for c in drop_raw if c in window_feat.columns],
                                    errors="ignore")

    for fname in feature_names:
        if fname not in window_feat.columns:
            window_feat[fname] = 0.0

    seq = window_feat[feature_names].values[-SEQ_LENGTH:]
    if np.isnan(seq).any():
        valid_mask = ~np.isnan(seq).any(axis=1)
        if valid_mask.any():
            last_valid = seq[valid_mask][-1]
            for i in range(len(seq)):
                if np.isnan(seq[i]).any():
                    seq[i] = last_valid
        else:
            return 0.0

    scaled = scaler.transform(seq)
    seq_t = torch.FloatTensor(scaled).unsqueeze(0).to(DEVICE)

    model.eval()
    with torch.no_grad():
        pred = model(seq_t).item()

    return pred


# ---------------------------------------------------------------------------
# Public API for external consumers (scan.py --ml mode)
# ---------------------------------------------------------------------------

def fetch_recent_data(ticker: str, days: int = 500) -> Optional[pd.DataFrame]:
    """Fetch recent daily data for a ticker with column normalization."""
    end = datetime.now()
    start = end - timedelta(days=days)
    raw = yf.download(ticker, start=start, end=end, interval="1d",
                      progress=False, threads=False)
    if raw.empty:
        return None
    if isinstance(raw.columns, pd.MultiIndex):
        df = raw.iloc[:, :5].copy()
        df.columns = ["Open", "High", "Low", "Close", "Volume"]
    else:
        rename_map = {}
        for col in raw.columns:
            cl = str(col).lower()
            if "open" in cl:
                rename_map[col] = "Open"
            elif "high" in cl:
                rename_map[col] = "High"
            elif "low" in cl:
                rename_map[col] = "Low"
            elif "close" in cl and "adj" not in cl:
                rename_map[col] = "Close"
            elif "volume" in cl:
                rename_map[col] = "Volume"
        if rename_map:
            df = raw.rename(columns=rename_map).copy()
        else:
            df = raw.copy()
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    return df


def load_model_for_ticker(
    ticker: str,
    model_dir: Path,
) -> Tuple[Optional[dict], Optional[dict], Optional[MinMaxScaler]]:
    """Load a trained model's state_dict, config, and scaler from disk."""
    from sklearn.preprocessing import MinMaxScaler as _MS
    model_path = model_dir / f"{ticker}.pt"
    config_path = model_dir / f"{ticker}_config.json"
    scaler_path = model_dir / f"{ticker}_scaler.pkl"

    if not model_path.exists():
        return None, None, None

    with open(model_path, "rb") as f:
        save_data = torch.load(f, map_location=DEVICE, weights_only=False)
    with open(config_path) as f:
        config = json.load(f)

    if "model_state" in save_data:
        model_state = save_data["model_state"]
        if scaler_path.exists():
            with open(scaler_path, "rb") as sf:
                scaler = pickle.load(sf)
        else:
            return None, None, None
    elif "model_state_dict" in save_data:
        model_state = save_data["model_state_dict"]
        scaler = save_data.get("scaler", None)
        if scaler is None:
            return None, None, None
    else:
        return None, None, None

    return model_state, config, scaler


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Swing Trade ML Pipeline")
    parser.add_argument("--ticker", help="Train one ticker (default: all watchlist)")
    parser.add_argument("--years", type=float, default=5.0, help="Years of history")
    parser.add_argument("--list", action="store_true", help="List trained models")
    parser.add_argument("--predict", action="store_true", help="Run live prediction + fusion")
    parser.add_argument("--epochs", type=int, default=None, help="Training epochs (default: 50)")
    parser.add_argument("--patience", type=int, default=None, help="Early stopping patience (default: 5)")
    args = parser.parse_args()

    if args.list:
        models = sorted(MODEL_DIR.glob("*.pt"))
        if not models:
            print("No trained models yet.")
        else:
            print("Trained models:")
            for m in models:
                cfg = MODEL_DIR / f"{m.stem}_config.json"
                info = ""
                if cfg.exists():
                    with open(cfg) as f:
                        info = f" (dir_acc={json.load(f).get('dir_acc', '?')}%)"
                print(f"  {m.name}{info}")
        return

    tickers = [args.ticker] if args.ticker else WATCHLIST
    epochs = args.epochs if args.epochs is not None else EPOCHS
    patience = args.patience if args.patience is not None else PATIENCE

    if args.predict:
        print("=" * 60)
        print(f"  ML PREDICTION + SCANNER FUSION - {datetime.now().strftime('%Y-%m-%d')}")
        print("=" * 60)

        fusion = {}
        for ticker in tickers:
            model_path = MODEL_DIR / f"{ticker}.pt"
            config_path = MODEL_DIR / f"{ticker}_config.json"
            scaler_path = MODEL_DIR / f"{ticker}_scaler.pkl"

            if not model_path.exists():
                print(f"  {ticker}: no model - skipping")
                continue

            with open(model_path, "rb") as f:
                save_data = torch.load(f, map_location=DEVICE, weights_only=False)
            with open(config_path) as f:
                config = json.load(f)

            if "model_state" in save_data:
                model_state = save_data["model_state"]
                scaler_path = MODEL_DIR / f"{ticker}_scaler.pkl"
                if scaler_path.exists():
                    with open(scaler_path, "rb") as sf:
                        scaler = pickle.load(sf)
                else:
                    print(f"  {ticker}: missing scaler file")
                    continue
            elif "model_state_dict" in save_data:
                model_state = save_data["model_state_dict"]
                scaler = save_data.get("scaler", None)
                if scaler is None:
                    print(f"  {ticker}: missing scaler in model file")
                    continue
            else:
                print(f"  {ticker}: unrecognized model file format")
                continue

            input_size = config["input_size"]
            if HAS_BFQR:
                model = xLSTM(input_size=input_size, hidden_size=HIDDEN_SIZE,
                              num_layers=NUM_LAYERS, output_size=1)
            else:
                model = SimpleLSTM(input_size=input_size, hidden_size=HIDDEN_SIZE,
                                   num_layers=NUM_LAYERS, output_size=1)
            model.load_state_dict(model_state)
            model.to(DEVICE)

            import yfinance
            end = datetime.now()
            start = end - timedelta(days=500)
            raw = yfinance.download(ticker, start=start, end=end, interval="1d",
                                     progress=False, threads=False)
            if raw.empty:
                print(f"  {ticker}: no recent data")
                continue
            if isinstance(raw.columns, pd.MultiIndex):
                df = raw.iloc[:, :5].copy()
                df.columns = ["Open", "High", "Low", "Close", "Volume"]
            else:
                rename_map = {}
                for col in raw.columns:
                    cl = str(col).lower()
                    if "open" in cl: rename_map[col] = "Open"
                    elif "high" in cl: rename_map[col] = "High"
                    elif "low" in cl: rename_map[col] = "Low"
                    elif "close" in cl and "adj" not in cl: rename_map[col] = "Close"
                    elif "volume" in cl: rename_map[col] = "Volume"
                if rename_map:
                    df = raw.rename(columns=rename_map).copy()
                else:
                    df = raw.copy()
            df.index = pd.to_datetime(df.index)
            df = df.sort_index()

            pred = predict_one(model, scaler, config["feature_names"], df)
            fusion[ticker] = pred
            direction = "BULLISH" if pred > 0.01 else ("BEARISH" if pred < -0.01 else "NEUTRAL")
            print(f"  {ticker}: ML {pred*100:+.2f}% over {HORIZON}d -> {direction}")

        print()
        print("-" * 60)
        print("  SCANNER RESULTS + FUSION")
        print("-" * 60)

        import yfinance
        from scan import analyze_ticker, WATCHLIST as SCAN_WATCHLIST

        for ticker in SCAN_WATCHLIST:
            end = datetime.now()
            start = end - timedelta(days=400)
            raw = yfinance.download(ticker, start=start, end=end, interval="1d",
                                     progress=False, threads=False)
            if raw.empty:
                continue
            if isinstance(raw.columns, pd.MultiIndex):
                df = raw.iloc[:, :5].copy()
                df.columns = ["Open", "High", "Low", "Close", "Volume"]
            else:
                rename_map = {}
                for col in raw.columns:
                    cl = str(col).lower()
                    if "open" in cl: rename_map[col] = "Open"
                    elif "high" in cl: rename_map[col] = "High"
                    elif "low" in cl: rename_map[col] = "Low"
                    elif "close" in cl and "adj" not in cl: rename_map[col] = "Close"
                    elif "volume" in cl: rename_map[col] = "Volume"
                if rename_map:
                    df = raw.rename(columns=rename_map).copy()
                else:
                    df = raw.copy()
            df.index = pd.to_datetime(df.index)
            df = df.sort_index()

            if HAS_BFQR:
                df_feat = engineer_features(df.rename(columns={"Close": "Close/Last"}))
                df_feat = df_feat.rename(columns={"Close/Last": "Close"})
            else:
                df_feat = builtin_features(df)

            result = analyze_ticker(ticker, df)
            ml = fusion.get(ticker, 0.0)

            fused = result["signal"]
            fused_strength = result["strength"]
            if result["signal"] == "BUY" and ml > 0.005:
                fused = "BUY"
                fused_strength = "strong"
            elif result["signal"] == "BUY" and ml < -0.005:
                fused = "WATCH"
                fused_strength = "watch"
            elif result["signal"] == "SELL" and ml < -0.005:
                fused = "SELL"
                fused_strength = "strong"
            elif result["signal"] == "SELL" and ml > 0.005:
                fused = "WATCH"
                fused_strength = "watch"

            print(f"  {ticker}: scanner={result['signal']:5s} RSI={result['rsi']:.1f} "
                  f"SMA50=${result['sma_50']:.2f} SMA200=${result['sma_200']:.2f} "
                  f"dip={result['dip_pct']:.1f}% ML={ml*100:+.2f}% -> fused={fused:5s} ({fused_strength})")

        return

    # Training mode - use local vars to avoid global declaration issues
    _epochs = epochs
    _patience = patience

    for ticker in tickers:
        print()
        print("=" * 60)
        print(f"  TRAINING: {ticker}")
        print("=" * 60)

        data = prepare_ticker(ticker, years=args.years)
        if data is None:
            print(f"  Skipping {ticker} - no data")
            continue

        model = build_model(input_size=len(data["feature_names"]))

        # Temporarily override module-level constants for training
        import ml_pipeline as _mod
        _mod.EPOCHS = _epochs
        _mod.PATIENCE = _patience

        result = train_model(model, data)

        model_path = MODEL_DIR / f"{ticker}.pt"
        config_path = MODEL_DIR / f"{ticker}_config.json"
        scaler_path = MODEL_DIR / f"{ticker}_scaler.pkl"

        torch.save({"model_state": result["model_state"],
                    "scaler": result["scaler"]}, model_path)

        config = {
            "ticker": ticker,
            "input_size": len(data["feature_names"]),
            "hidden_size": HIDDEN_SIZE,
            "num_layers": NUM_LAYERS,
            "seq_length": SEQ_LENGTH,
            "horizon": HORIZON,
            "feature_names": result["feature_names"],
            "dir_acc": result["dir_acc"],
            "corr": result["corr"],
            "best_val_loss": result["best_val_loss"],
            "trained_at": datetime.now().isoformat(),
        }
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)

        with open(scaler_path, "wb") as f:
            pickle.dump(result["scaler"], f)

        print(f"  Saved: {model_path}")
        print(f"  Dir acc: {result['dir_acc']:.1f}% | Corr: {result['corr']:.3f}")

    print()
    print("Training complete.")


if __name__ == "__main__":
    main()
