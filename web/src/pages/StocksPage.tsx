import { useState } from "react";
import { Button } from "@nous-research/ui/ui/components/button";
import { Input } from "@nous-research/ui/ui/components/input";
import {
  Card,
  CardContent,
  CardHeader,
  CardTitle,
} from "@nous-research/ui/ui/components/card";

export default function StocksPage() {
  const [ticker, setTicker] = useState<string>("");
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const fetchStock = async () => {
    if (!ticker) return;
    setLoading(true);
    setError(null);
    try {
      // Using public Yahoo Finance API for demo purposes.
      const res = await fetch(
        `https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(
          ticker,
        )}?range=1mo&interval=1d`,
      );
      if (!res.ok) throw new Error(`Status ${res.status}`);
      const json = await res.json();
      setData(json.chart?.result?.[0] ?? null);
    } catch (e: any) {
      setError(e.message ?? "Fetch error");
    } finally {
      setLoading(false);
    }
  };

  return (
    <Card className="max-w-2xl mx-auto mt-8">
      <CardHeader>
        <CardTitle>Stock Analysis Dashboard</CardTitle>
      </CardHeader>
      <CardContent>
        <div className="flex gap-2 mb-4">
          <Input
            placeholder="Ticker symbol (e.g. AAPL)"
            value={ticker}
            onChange={(e) => setTicker(e.currentTarget.value.toUpperCase())}
          />
          <Button onClick={fetchStock} disabled={loading || !ticker}>
            {loading ? "Loading…" : "Fetch"}
          </Button>
        </div>
        {error && (
          <div className="text-sm text-destructive">Error: {error}</div>
        )}
        {data && (
          <pre className="overflow-auto bg-muted p-2 rounded max-h-96">
            {JSON.stringify(data, null, 2)}
          </pre>
        )}
      </CardContent>
    </Card>
  );
}
