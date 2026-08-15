# Hermes Agent with Local Ollama Setup Guide

This guide provides the exact steps to configure, install, and run `hermes-agent` using a local Ollama instance hosting `gpt-oss:120b` on Ubuntu/Linux with Conda.

---

## 1. Prerequisites Verification

Verify that your local Ollama daemon is running and serving `gpt-oss:120b`:

```bash
curl http://127.0.0.1:11434/v1/models
```

---

## 2. Environment Setup & Execution Steps

### Step 1: Clean Shell & Deactivate Broken Environments
Deactivate any lingering virtual environments or active base Conda environments to prevent `$PATH` conflicts:

```bash
deactivate 2>/dev/null || true
conda deactivate
```

---

### Step 2: Create Dedicated Python 3.12 Conda Environment
`hermes-agent` requires Python `>=3.11, <3.14`. Create and activate a fresh Python 3.12 environment:

```bash
conda create -n hermes python=3.12 -y
conda activate hermes
```

---

### Step 3: Install `hermes-agent` in Editable Mode
Navigate to your local repository directory and install the package using `pyproject.toml`:

```bash
cd ~/hermes-agent
pip install -e .
```

---

### Step 4: Launch Hermes Agent with Local Ollama Backend
Run `hermes-agent` connected directly to your local Ollama instance with `gpt-oss:120b`:

```bash
OPENAI_API_BASE=http://127.0.0.1:11434/v1 OPENAI_API_KEY=ollama MODEL_NAME=gpt-oss:120b hermes chat
```
