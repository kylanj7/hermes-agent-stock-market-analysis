#!/usr/bin/env bash
cd /home/kylan/hermes-agent

# Run swing analysis and capture JSON output
json_file="/tmp/swing_signal_$(date +%Y%m%d).json"
time python3 swing_analysis.py > "$json_file"

# Function to compute sentiment from snippets
compute_sentiment() {
  local text="$1"
  local pos_words=(gain up beat "record high" rally surge increase)
  local neg_words=(drop fall miss loss decline slump decrease)
  local p=0 n=0
  local low=$(echo "$text" | tr '[:upper:]' '[:lower:]')
  for w in "${pos_words[@]}"; do
    if grep -iq "${w}" <<<"$low"; then ((p++)); fi
  done
  for w in "${neg_words[@]}"; do
    if grep -iq "${w}" <<<"$low"; then ((n++)); fi
  done
  if (( p > n )); then echo "↑"
  elif (( n > p )); then echo "↓"
  else echo "↔"
  fi
}

# Process each ticker, fetch news snippets, compute sentiment, and append to ledger with sentiment field
ledger_file="swing_ledger.jsonl"
if [ -f "$ledger_file" ]; then rm -f "$ledger_file.tmp"; else touch "$ledger_file.tmp"; fi
jq -c '.[]' "$json_file" | while read -r entry; do
  ticker=$(echo "$entry" | jq -r .ticker)
  # Fetch up to 3 news snippets – prefer Firecrawl if API key is set, otherwise fall back to DuckDuckGo
    if [ -n "$FIRECRAWL_API_KEY" ]; then
      snippets=$(curl -s -H "Authorization: Bearer $FIRECRAWL_API_KEY" \
          "http://localhost:3002/v1/extract?url=https://www.google.com/search?q=${ticker}%20stock%20news&extractor=markdown")
    else
      snippets=$(wget -qO- "https://html.duckduckgo.com/html/?q=${ticker}%20stock%20news" |
        grep -i '<a class="result__a"' | head -n 3 |
        sed -E 's/.*>([^<]+)<.*/\\1/')
    fi
  sentiment=$(compute_sentiment "$snippets")
  # Add sentiment field
  entry_with_sentiment=$(echo "$entry" | jq --arg s "$sentiment" '. + {sentiment: $s}')
  echo "$entry_with_sentiment" >> "${ledger_file}.tmp"
done
# Replace ledger with updated version (preserve order)
mv "${ledger_file}.tmp" "$ledger_file"

# Build markdown table summarizing results
table_file="/tmp/swing_report_$(date +%Y%m%d_%H%M).md"
{
  echo "| Ticker | Price | SMA‑50 | SMA‑200 | Volume Spike | Signal | Sentiment |"
  echo "|---|---|---|---|---|---|---|"
} > "$table_file"
jq -r '[.ticker, (.price|tostring), (.sma50|tostring), (.sma200|tostring), (if (.avg_vol_50d != null and .latest_vol != null and (.latest_vol > .avg_vol_50d * 2)) then "Yes" else "No" end), .signal, .sentiment] | "| \(.[]) |"' "$ledger_file" >> "$table_file"

# Send via Telegram (uses Hermes CLI). If no home channel set, specify the bot token‑derived chat if known.
if hermes send --to telegram "$(cat $table_file)"; then
  echo "Report sent to Telegram."
else
  echo "Failed to send Telegram message – check Hermes config."
fi
