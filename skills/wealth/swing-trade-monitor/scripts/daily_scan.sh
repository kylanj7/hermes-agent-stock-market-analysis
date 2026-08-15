#!/usr/bin/env bash
# Daily swing-trade scan with ML fusion
# Runs at 08:00 AM ET daily via cron
# Output: text report suitable for notification delivery

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PATH="/home/kylan/miniconda3/envs/xlstm-quant/bin:$PATH"

# SCRIPT_DIR is the scripts/ directory; cd to parent so ml_pipeline.py can find models/
cd "$SCRIPT_DIR/.." || exit 1

echo "=== Swing Trade Daily Scan + ML Fusion — $(date) ==="
echo ""

python scripts/ml_pipeline.py --predict 2>&1

echo ""
echo "=== Done at $(date) ==="
