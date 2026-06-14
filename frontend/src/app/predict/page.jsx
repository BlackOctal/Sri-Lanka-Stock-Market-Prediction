"use client";
// app/predict/page.jsx — ML Prediction Page

import { useState, useEffect, Suspense } from "react";
import { useSearchParams } from "next/navigation";
import api from "@/lib/api";
import { Card, Badge, Spinner, SectionHeader, ProgressBar, ErrorBox } from "@/components/ui";
import { LineChart } from "@/components/charts";

const COMPANIES = [
  { ticker: "JKH.N0000",  name: "John Keells Holdings PLC" },
  { ticker: "COMB.N0000", name: "Commercial Bank of Ceylon PLC" },
  { ticker: "HNB.N0000",  name: "Hatton National Bank PLC" },
  { ticker: "SAMP.N0000", name: "Sampath Bank PLC" },
  { ticker: "DIAL.N0000", name: "Dialog Axiata PLC" },
  { ticker: "NTB.N0000",  name: "Nations Trust Bank PLC" },
  { ticker: "LION.N0000", name: "Lion Brewery (Ceylon) PLC" },
  { ticker: "DIPD.N0000", name: "Dipped Products PLC" },
  { ticker: "TKYO.N0000", name: "Tokyo Cement Company (Lanka) PLC" },
  { ticker: "VONE.N0000", name: "Vallibel One PLC" },
  { ticker: "CTC.N0000",  name: "Ceylon Tobacco Company PLC" },
  { ticker: "CARG.N0000", name: "Cargills (Ceylon) PLC" },
  { ticker: "ASIR.N0000", name: "Aitken Spence Hotel Holdings PLC" },
  { ticker: "CARS.N0000", name: "Expolanka Holdings PLC" },
  { ticker: "BFL.N0000",  name: "Browns Finance Ltd" },
  { ticker: "JINS.N0000", name: "John Keells Insurance PLC" },
  { ticker: "PARQ.N0000", name: "Paradise Resorts PLC" },
];

const fmt    = (n) => n != null ? `Rs. ${Number(n).toLocaleString("en-LK", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}` : "—";
const fmtPct = (n) => n != null ? `${n > 0 ? "+" : ""}${Number(n).toFixed(2)}%` : "—";
const pctClr = (n) => n > 0 ? "#22c55e" : n < 0 ? "#ef4444" : "#64748b";

function PredictInner() {
  const params = useSearchParams();
  const defaultTicker = params.get("ticker") || "JKH.N0000";

  const [ticker,    setTicker]    = useState(defaultTicker);
  const [date,      setDate]      = useState(new Date().toISOString().split("T")[0]);
  const [priceInput,setPriceInput]= useState("");
  const [result,    setResult]    = useState(null);
  const [loading,   setLoading]   = useState(false);
  const [history,   setHistory]   = useState([]);
  const [intraday,  setIntraday]  = useState([]);
  const [quote,     setQuote]     = useState(null);

  // Load quote + history when ticker changes
  useEffect(() => {
    api.getStock(ticker).then(r => {
      if (r?.quote) setQuote(r.quote);
    });
    api.getHistory(ticker, 30).then(r => {
      if (r?.history) setHistory(r.history);
    });
    api.getIntraday(ticker).then(r => {
      if (r?.ticks) setIntraday(r.ticks);
    });
    setResult(null);
  }, [ticker]);

  async function runPrediction() {
    setLoading(true);
    setResult(null);
    const res = await api.predict(
      ticker, date,
      priceInput ? parseFloat(priceInput) : undefined
    );
    setResult(res?.prediction || null);
    setLoading(false);
  }

  const company = COMPANIES.find(c => c.ticker === ticker);

  // Build chart data with predicted price overlay
  const histChartData = history.map(h => ({ time: h.date.slice(5), price: h.close }));
  const extraLine = result?.predicted_price || null;

  return (
    <div style={{ maxWidth: 1100, margin: "0 auto", padding: "28px 24px" }}>
      <SectionHeader
        title="Stock Price Prediction"
        subtitle="Select a company and date to get an ML-powered BUY/SELL prediction"
      />

      {/* Controls */}
      <Card style={{ marginBottom: 22 }}>
        <div style={{ display: "flex", gap: 16, flexWrap: "wrap", alignItems: "flex-end" }}>
          {/* Company selector */}
          <div style={{ flex: "1 1 240px" }}>
            <label style={{ fontSize: 11, color: "#64748b", display: "block", marginBottom: 6 }}>
              COMPANY
            </label>
            <select
              value={ticker}
              onChange={e => setTicker(e.target.value)}
              style={{
                width: "100%", background: "#12122a",
                border: "1px solid #2d2d5a", borderRadius: 10,
                padding: "10px 14px", color: "#e2e8f0",
                fontSize: 13, outline: "none",
              }}
            >
              {COMPANIES.map(c => (
                <option key={c.ticker} value={c.ticker}>{c.ticker.replace(".N0000","")} — {c.name}</option>
              ))}
            </select>
          </div>

          {/* Date picker */}
          <div>
            <label style={{ fontSize: 11, color: "#64748b", display: "block", marginBottom: 6 }}>
              PREDICTION DATE
            </label>
            <input
              type="date"
              value={date}
              onChange={e => setDate(e.target.value)}
              style={{
                background: "#12122a", border: "1px solid #2d2d5a",
                borderRadius: 10, padding: "10px 14px",
                color: "#e2e8f0", fontSize: 13, outline: "none",
                fontFamily: "var(--font-mono)",
              }}
            />
          </div>

          {/* Optional price override */}
          <div>
            <label style={{ fontSize: 11, color: "#64748b", display: "block", marginBottom: 6 }}>
              CURRENT PRICE (optional)
            </label>
            <input
              type="number"
              placeholder={quote ? `Rs. ${quote.last_price}` : "Auto-detect"}
              value={priceInput}
              onChange={e => setPriceInput(e.target.value)}
              style={{
                background: "#12122a", border: "1px solid #2d2d5a",
                borderRadius: 10, padding: "10px 14px",
                color: "#e2e8f0", fontSize: 13, outline: "none",
                width: 160,
              }}
            />
          </div>

          <button
            onClick={runPrediction}
            disabled={loading}
            style={{
              background: loading ? "#1e1e3a" : "linear-gradient(135deg,#6366f1,#8b5cf6)",
              border: "none", borderRadius: 10,
              padding: "11px 28px", color: "white",
              fontWeight: 700, fontSize: 13,
              cursor: loading ? "not-allowed" : "pointer",
              letterSpacing: "0.3px",
            }}
          >
            {loading ? "Analysing..." : "Run Prediction →"}
          </button>
        </div>

        {/* Live quote strip */}
        {quote && (
          <div style={{ display: "flex", gap: 22, marginTop: 18, paddingTop: 18, borderTop: "1px solid #1e1e3a", flexWrap: "wrap" }}>
            {[
              ["Current Price",  fmt(quote.last_price)],
              ["Today Change",   fmtPct(quote.change_pct), pctClr(quote.change_pct)],
              ["Open",           fmt(quote.open)],
              ["High",           fmt(quote.high)],
              ["Low",            fmt(quote.low)],
              ["Volume",         Number(quote.volume || 0).toLocaleString()],
              ["Market",         quote.market_status],
            ].map(([lbl, val, color]) => (
              <div key={lbl}>
                <div style={{ fontSize: 10, color: "#475569", marginBottom: 3 }}>{lbl}</div>
                <div style={{ fontSize: 13, fontWeight: 600, fontFamily: "var(--font-mono)", color: color || "#cbd5e1" }}>{val}</div>
              </div>
            ))}
          </div>
        )}
      </Card>

      {/* Prediction result */}
      {loading && (
        <Card style={{ marginBottom: 22, display: "flex", justifyContent: "center", padding: 40 }}>
          <div style={{ textAlign: "center" }}>
            <Spinner size={32} />
            <div style={{ marginTop: 12, color: "#64748b", fontSize: 13 }}>
              Running ML model on {company?.name}...
            </div>
          </div>
        </Card>
      )}

      {result && !loading && (
        <Card style={{ marginBottom: 22 }}>
          {/* Signal banner */}
          <div style={{
            background: result.signal === "BUY" ? "#052e1640" : "#2d070740",
            border: `1px solid ${result.signal === "BUY" ? "#166534" : "#991b1b"}`,
            borderRadius: 12, padding: "18px 22px",
            display: "flex", alignItems: "center", gap: 20, marginBottom: 20,
            flexWrap: "wrap",
          }}>
            <div style={{
              fontSize: 52,
              color: result.signal === "BUY" ? "#4ade80" : "#f87171",
            }}>
              {result.signal === "BUY" ? "↑" : "↓"}
            </div>
            <div>
              <div style={{
                fontSize: 26, fontWeight: 800,
                color: result.signal === "BUY" ? "#4ade80" : "#f87171",
              }}>
                {result.signal} · {result.confidence}% Confidence
              </div>
              <div style={{ fontSize: 13, color: "#94a3b8", marginTop: 4 }}>
                {result.interpretation}
              </div>
              <div style={{ fontSize: 11, color: "#475569", marginTop: 6 }}>
                Model: {result.model_used}
              </div>
            </div>
          </div>

          {/* Metric grid */}
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit,minmax(150px,1fr))", gap: 12 }}>
            {[
              ["BUY Probability",  `${result.probability_buy}%`,   "#4ade80"],
              ["SELL Probability", `${result.probability_sell}%`,  "#f87171"],
              ["Current Price",    fmt(result.current_price),       "#e2e8f0"],
              ["Predicted Price",  fmt(result.predicted_price),     "#fbbf24"],
              ["Est. Change",      fmtPct(result.price_change_pct), pctClr(result.price_change_pct)],
              ["Confidence",       `${result.confidence}%`,         "#a5b4fc"],
            ].map(([lbl, val, color]) => (
              <div key={lbl} style={{
                background: "#12122a", border: "1px solid #1e1e3a",
                borderRadius: 10, padding: "12px 16px",
              }}>
                <div style={{ fontSize: 10, color: "#475569", marginBottom: 4, textTransform: "uppercase" }}>{lbl}</div>
                <div style={{ fontSize: 17, fontWeight: 700, fontFamily: "var(--font-mono)", color }}>{val}</div>
              </div>
            ))}
          </div>

          {/* Probability bars */}
          <div style={{ marginTop: 18, display: "flex", flexDirection: "column", gap: 10 }}>
            <div style={{ fontSize: 12, color: "#64748b", marginBottom: 4 }}>Probability Distribution</div>
            <div>
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11, marginBottom: 5 }}>
                <span style={{ color: "#4ade80" }}>BUY</span>
                <span style={{ color: "#4ade80", fontFamily: "var(--font-mono)" }}>{result.probability_buy}%</span>
              </div>
              <ProgressBar value={result.probability_buy} max={100} color="#22c55e" />
            </div>
            <div>
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11, marginBottom: 5 }}>
                <span style={{ color: "#f87171" }}>SELL</span>
                <span style={{ color: "#f87171", fontFamily: "var(--font-mono)" }}>{result.probability_sell}%</span>
              </div>
              <ProgressBar value={result.probability_sell} max={100} color="#ef4444" />
            </div>
          </div>
        </Card>
      )}

      {/* Charts side by side */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 18 }}>
        <Card>
          <SectionHeader title="Today's Intraday" subtitle="Price movement (simulated if market closed)" />
          <LineChart data={intraday} xKey="time" yKey="price" height={180} extraLine={extraLine} />
        </Card>
        <Card>
          <SectionHeader title="30-Day History" subtitle="Closing prices" />
          <LineChart data={histChartData} xKey="time" yKey="price" height={180} extraLine={extraLine} />
        </Card>
      </div>
    </div>
  );
}

export default function PredictPage() {
  return (
    <Suspense fallback={<div style={{ padding: 40, color: "#64748b", textAlign: "center" }}><Spinner /></div>}>
      <PredictInner />
    </Suspense>
  );
}