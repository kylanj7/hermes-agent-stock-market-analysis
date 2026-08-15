---

## ML Pipeline — xLSTM Models for Forward Return Prediction

In addition to the rule-based scanner, a machine-learning layer trains one model per ticker on historical market data and predicts 5-day forward returns. The ML prediction acts as a **conviction modifier** on scanner signals — it does not override the rules; it adjusts confidence.

### Architecture: Dual-Signal Fusion

| Layer | Role | What it does |
|-------|------|-------------|
| **Scanner** (rules) | Risk governor, gatekeeper | RSI/SMA/volume signals — interpretable, transparent, strategy-defining |
| **ML** (xLSTM) | Conviction adjuster | Predicts 5-day forward return from recent market data — catches statistical patterns rules miss |
| **Fusion** | Combined output | Scanner stays in charge; ML adjusts conviction up or down |

**Fusion logic:**
- Scanner BUY + ML predicts positive return → **strong BUY** (ML confirms)
- Scanner BUY + ML predicts negative return → **WATCH** (ML disagrees, downgrade)
- Scanner SELL + ML confirms decline → **strong SELL**
- Scanner SELL + ML disagrees → **WATCH** (hold back)
- Scanner HOLD → ML prediction noted but no signal change

### Model per Ticker

Each ticker gets its own xLSTM model trained on 5 years of daily OHLCV data. Tickers have unique dynamics — volatility profiles, volume patterns, sector behavior — so a shared model would underperform.

**Why one model per ticker:**
- NVDA's volatility regime differs from TSM's
- AMD's volume spikes have different meaning than AVGO's
- A single model would average away the patterns that matter per ticker

### Training Pipeline

**File:** `scripts/ml_pipeline.py`

```bash
# Train all 5 tickers (default)
python ml_pipeline.py

# Train one ticker
python ml_pipeline.py --ticker NVDA

# Train with custom epochs/patience
python ml_pipeline.py --ticker AMD --epochs 50 --patience 5

# List trained models
python ml_pipeline.py --list

# Run live prediction + scanner fusion
python ml_pipeline.py --predict
```

**What happens during training:**
1. Fetch 5 years of daily OHLCV from Yahoo Finance (yfinance)
2. Engineer features using BFQR's `data_prep.engineer_features` (8 features: returns, volatility ratios, MA distances, volume ratios, HL range)
3. Target: 5-day forward return (next 5 days' close / current close - 1)
4. Temporal split: 70% train, 15% validation, 15% test
5. Create 30-day sliding-window sequences (SEQ_LENGTH=30)
6. Train xLSTM (2 layers, 128 hidden units) with MSE loss + early stopping (patience=5)
7. Save model state + config + scaler per ticker

**Model artifacts** (in `scripts/models/`):
- `{ticker}.pt` — model weights
- `{ticker}_config.json` — input size, feature names, metrics, train date
- `{ticker}_scaler.pkl` — fitted MinMaxScaler for feature normalization

### Prediction + Fusion

```bash
python ml_pipeline.py --predict
```

This runs two passes and fuses them:
1. **ML pass**: Load each ticker's model, fetch recent data, predict 5-day forward return
2. **Scanner pass**: Run the rule-based scanner on all 5 tickers
3. **Fusion**: Apply the fusion logic above and print combined results

**Example output:**
```
  NVDA: scanner=HOLD  ML= +1.90% → fused=HOLD  (neutral)
  AMD:  scanner=WATCH ML= +0.15% → fused=WATCH (watch)
        BUY: SMA-50 (512.84) > SMA-200 (321.47) — uptrend intact
        BUY: Price $488.32 is 10.7% below 20-day high ($546.92) — dip >=8.0%
  SMCI: scanner=SELL  ML= +0.73% -> fused=WATCH (watch)
        SELL: ML disagrees (pred +0.73%) — downgraded to WATCH
```

### Feature Engineering

Uses BFQR's `data_prep.engineer_features` when available (BFQR at `~/Coding/Brute-Force-Quantitative-Research/`), falling back to built-in features. The 8 features are:

| Feature | Description |
|---------|-------------|
| `Return_1` | 1-day percentage return |
| `Return_5` | 5-day percentage return |
| `Return_20` | 20-day percentage return |
| `Vol_Ratio` | 20-day vol / 60-day vol ratio |
| `Price_vs_MA20` | (Close - 20-day MA) / 20-day MA |
| `Price_vs_MA60` | (Close - 60-day MA) / 60-day MA |
| `HL_Range_Ratio` | High-Low range / 20-day avg range |
| `Volume_Ratio` | Volume / 20-day avg volume |

### HyperParameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| SEQ_LENGTH | 30 days | One month of lookback — captures short-term patterns without overfitting |
| HORIZON | 5 days | Swing trade holding period — predicts return over next trading week |
| EPOCHS | 30-50 | Early stopping triggers earlier (patience=3-5); 50 is ceiling |
| PATIENCE | 3-5 | Stops training when validation loss stops improving |
| HIDDEN_SIZE | 128 | Wide enough for 8 features, narrow enough to avoid overfitting |
| NUM_LAYERS | 2 | Shallow — deep LSTMs overfit on single-ticker time series |
| BATCH_SIZE | 32 | Standard for ~800 training samples |
| TRAIN_RATIO | 0.70 | Temporal split — most data for training |
| VAL_RATIO | 0.15 | Enough validation data for early stopping |
| LR | 0.001 | Adam default — works well for this scale |
| Dropout | 0.3 | Regularization for small datasets |

**Temporal splits** (not random): training uses older data, validation/test use newer — prevents look-ahead bias.

### Model Performance

Typical metrics from training (varies by ticker and market regime):

| Ticker | Dir Acc | Corr | Note |
|--------|---------|------|------|
| NVDA | ~54% | ~0.0 | Noisy large-cap — hard to predict 5-day moves |
| AMD | ~55% | ~-0.06 | Similar to NVDA, moderate directional edge |
| AVGO | ~54% | ~0.05 | Slightly positive correlation |
| SMCI | ~53% | ~-0.17 | High volatility, harder to predict |
| TSM | ~56% | ~0.24 | Best predictor — tighter trading range helps |

**Dir Acc** = directional accuracy (% of test predictions where sign matches actual).
**Corr** = Pearson correlation between predicted and actual returns.

A model with 55% directional accuracy and low correlation is a **weak signal** — it's meant to be a conviction modifier, not a standalone trading signal. The scanner's rules are the primary driver; ML tips the balance.

### Dependencies

- **Python 3.11+** with PyTorch (CUDA optional), scikit-learn, pandas, numpy, yfinance
- **BFQR xLSTM** (optional, at `~/Coding/Brute-Force-Quantitative-Research/`) — provides `data_prep.engineer_features` and `model.xLSTM`. When absent, the pipeline falls back to a built-in LSTM and feature set.
- **Conda env `xlstm-quant`** at `/home/kylan/miniconda3/envs/xlstm-quant/` has all dependencies including torch+CUDA.

### Weekly Retraining

Models should be retrained weekly to incorporate recent price action. The retrain cycle:
1. Run `python ml_pipeline.py` (trains all tickers, overwrites existing models)
2. Run `python ml_pipeline.py --predict` to verify fusion output
3. Cron the scan (which calls the ML pipeline for the fused report)

### Limitations

- 5-day forward returns are inherently noisy — even good models rarely exceed 60% directional accuracy
- ML predictions are **not** standalone trade signals — they modify scanner conviction
- Models trained on 5 years may not capture recent regime changes (e.g., post-2022 rate environment)
- yfinance data is unofficial and may have gaps/delays
- The ML layer adds complexity; for users who want pure rule-based scanning, skip `--predict`
