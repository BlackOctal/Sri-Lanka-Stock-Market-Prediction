"use client";
// app/page.jsx — Main Dashboard

import { useState, useEffect } from "react";
import api from "@/lib/api";
import { useStocks, useHealth, useModels } from "@/hooks/useApi";
import { Card, MetricCard, Badge, Spinner, SectionHeader, ErrorBox } from "@/components/ui";
import { LineChart } from "@/components/charts";

const COMPANIES = [
  { ticker: "JKH.N0000",  name: "John Keells Holdings PLC" },
  { ticker: "COMB.N0000", name: "Commercial Bank of Ceylon PLC" },
  { ticker: "HNB.N0000",  name: "Hatton National Bank PLC" },
  { ticker: "SAMP.N0000", name: "Sampath Bank PLC" },
  { ticker: "DIAL.N0000", name: "Dialog Axiata PLC" },
  { ticker: "NTB.N0000",  name: "Nations Trust Bank PLC" },
  { ticker: "LION.N0000", name: "Lion Brewery (Ceylon) PLC" },
  { ticker: "HNBA.N0000", name: "HNB Assurance PLC" },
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

const fmt    = (n: number | null | undefined): string => n != null ? `Rs. ${Number(n).toLocaleString("en-LK", { minimumFractionDigits: 2, maximumFractionDigits: 2 })}` : "—";
const fmtPct = (n: number | null | undefined): string => n != null ? `${n > 0 ? "+" : ""}${Number(n).toFixed(2)}%` : "—";
const pctClr = (n: number | null | undefined): string => (n ?? 0) > 0 ? "#22c55e" : (n ?? 0) < 0 ? "#ef4444" : "#64748b";

export default function Dashboard() {
  const { data: stocksRes, loading: stocksLoading, reload } = useStocks(60000);
  const { data: health } = useHealth();
  const { data: modelsRes } = useModels();

  const [selected,   setSelected]   = useState(COMPANIES[0]);
  const [intraday,   setIntraday]   = useState([]);
  const [intLoading, setIntLoading] = useState(false);
  const [search,     setSearch]     = useState("");
  const [lastUpdate, setLastUpdate] = useState("");

  const stocks = (stocksRes as any)?.data || [];
  const isMock = (stocksRes as any)?.is_mock || false;

  useEffect(() => {
    if (stocks.length) setLastUpdate(new Date().toLocaleTimeString("en-LK"));
  }, [stocks]);

  useEffect(() => {
    if (!selected) return;
    setIntLoading(true);
    api.getIntraday(selected.ticker)
      .then(r => setIntraday(r?.ticks || []))
      .finally(() => setIntLoading(false));
  }, [selected]);

  const liveData   = stocks.find((s: any) => s.ticker === selected?.ticker);
  const advancing  = stocks.filter((s: any) => (s.change_pct || 0) > 0).length;
  const declining  = stocks.filter((s: any) => (s.change_pct || 0) < 0).length;
  const bestStatic = (modelsRes as any)?.comparison?.summary?.best_static;

  const filtered = COMPANIES.filter(c =>
    c.name.toLowerCase().includes(search.toLowerCase()) ||
    c.ticker.toLowerCase().includes(search.toLowerCase())
  );

  return (
    <div style={{ display: "flex", height: "calc(100vh - 60px)", overflow: "hidden" }}>

      {/* ── Sidebar ── */}
      <aside style={{
        width: 270, flexShrink: 0,
        background: "#0a0a16",
        borderRight: "1px solid #1a1a2e",
        display: "flex", flexDirection: "column",
      }}>
        {/* Search */}
        <div style={{ padding: "14px 14px 10px" }}>
          <input
            placeholder="Search ticker or name..."
            value={search}
            onChange={e => setSearch(e.target.value)}
            style={{
              width: "100%", background: "#12122a",
              border: "1px solid #1e1e3a", borderRadius: 8,
              padding: "8px 12px", color: "#e2e8f0",
              fontSize: 12, outline: "none", boxSizing: "border-box",
            }}
          />
        </div>

        {/* Stock List */}
        <div style={{ overflowY: "auto", flex: 1 }}>
          {filtered.map(c => {
              const live = stocks.find((s: any) => s.ticker === c.ticker);
              const sel  = selected?.ticker === c.ticker;
              return (
                <div
                  key={c.ticker}
                  onClick={() => setSelected(c)}
                  style={{
                    padding: "10px 14px",
                    cursor: "pointer",
                    borderLeft: sel ? "3px solid #6366f1" : "3px solid transparent",
                    background: sel ? "#12122a" : "transparent",
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between" }}>
                    <div>
                      <div style={{ fontSize: 12, fontWeight: 600, fontFamily: "var(--font-mono)",
                        color: sel ? "#a5b4fc" : "#94a3b8" }}>
                        {c.ticker.replace(".N0000", "")}
                      </div>
                      <div style={{ fontSize: 10, color: "#475569", marginTop: 1,
                        maxWidth: 140, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                        {c.name}
                      </div>
                    </div>
                    {live && (
                      <div style={{ textAlign: "right" }}>
                        <div style={{ fontSize: 12, fontFamily: "var(--font-mono)", fontWeight: 600, color: "#e2e8f0" }}>
                          Rs.{Number(live.last_price).toFixed(2)}
                        </div>
                        <div style={{ fontSize: 10, color: pctClr(live.change_pct), fontFamily: "var(--font-mono)" }}>
                          {fmtPct(live.change_pct)}
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              );
            })}
        </div>
      </aside>

      {/* ── Main ── */}
      <div style={{ flex: 1, overflowY: "auto", padding: "22px 26px" }}>

        {/* Mock warning */}
        {isMock && (
          <div style={{
            background: "#78350f22", border: "1px solid #92400e",
            borderRadius: 10, padding: "10px 16px", marginBottom: 18,
            fontSize: 12, color: "#fbbf24",
          }}>
            ⚠ Live CSE API unavailable — showing simulated prices. Predictions still use real ML models.
          </div>
        )}

        {/* Top stat row */}
        <div style={{ display: "grid", gridTemplateColumns: "repeat(4,1fr)", gap: 14, marginBottom: 22 }}>
          <MetricCard label="Total Stocks" value={stocks.length || 20} change={0} icon="📊" />
          <MetricCard label="Advancing" value={advancing} change={0} color="#22c55e" icon="↑" />
          <MetricCard label="Declining"  value={declining} change={0} color="#ef4444" icon="↓" />
          <MetricCard label="Best Model"
            value={bestStatic?.model?.split(" ")[0] || "—"}
            change={0}
            color="#a5b4fc"
            icon="🤖"
          />
        </div>

        {/* Selected stock header */}
        {liveData ? (
          <Card style={{ marginBottom: 20 }}>
            <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: 12 }}>
              <div>
                <div style={{ fontSize: 11, color: "#6366f1", fontFamily: "var(--font-mono)", marginBottom: 4 }}>
                  {selected?.ticker}
                </div>
                <div style={{ fontSize: 20, fontWeight: 700, letterSpacing: "-0.4px" }}>
                  {selected?.name}
                </div>
              </div>
              <div style={{ textAlign: "right" }}>
                <div style={{ fontSize: 28, fontWeight: 700, fontFamily: "var(--font-mono)" }}>
                  {fmt(liveData.last_price)}
                </div>
                <div style={{ fontSize: 15, fontWeight: 600, color: pctClr(liveData.change_pct), fontFamily: "var(--font-mono)" }}>
                  {(liveData.change || 0) >= 0 ? "▲" : "▼"} Rs.{Math.abs(liveData.change || 0).toFixed(2)} ({fmtPct(liveData.change_pct)})
                </div>
              </div>
            </div>

            <div style={{ display: "flex", gap: 28, marginTop: 16, flexWrap: "wrap" }}>
              {[
                ["Open",       fmt(liveData.open)],
                ["High",       fmt(liveData.high)],
                ["Low",        fmt(liveData.low)],
                ["Prev Close", fmt(liveData.prev_close)],
                ["Volume",     Number(liveData.volume || 0).toLocaleString()],
                ["Turnover",   liveData.turnover ? `Rs.${(liveData.turnover / 1e6).toFixed(2)}M` : "—"],
              ].map(([lbl, val]) => (
                <div key={lbl}>
                  <div style={{ fontSize: 10, color: "#475569", marginBottom: 2 }}>{lbl}</div>
                  <div style={{ fontSize: 13, fontWeight: 600, fontFamily: "var(--font-mono)", color: "#cbd5e1" }}>{val}</div>
                </div>
              ))}
              <div>
                <div style={{ fontSize: 10, color: "#475569", marginBottom: 2 }}>Status</div>
                <Badge variant={liveData.market_status === "OPEN" ? "buy" : "sell"}>
                  ● {liveData.market_status}
                </Badge>
              </div>
            </div>
          </Card>
        ) : (
          <Card style={{ marginBottom: 20, display: "flex", justifyContent: "center", padding: 32 }}>
            {stocksLoading ? <Spinner /> : <span style={{ color: "#475569" }}>Select a company</span>}
          </Card>
        )}

        {/* Intraday chart */}
        <Card style={{ marginBottom: 20 }}>
          <SectionHeader
            title="Today's Price Movement"
            subtitle={`${intraday.length} data points · CSE 09:30–14:30`}
            action={
              <a href={`/predict?ticker=${selected?.ticker}`}
                style={{
                  background: "linear-gradient(135deg,#6366f1,#8b5cf6)",
                  border: "none", borderRadius: 8, padding: "8px 18px",
                  color: "white", fontWeight: 600, fontSize: 12,
                  textDecoration: "none", display: "inline-block",
                }}>
                Predict →
              </a>
            }
          />
          {intLoading ? (
            <div style={{ display: "flex", justifyContent: "center", padding: 40 }}><Spinner /></div>
          ) : (
            <LineChart data={intraday} xKey="time" yKey="price" height={200} color="#6366f1" extraLine={null} />
          )}
        </Card>

        {/* System health */}
        {health && (
          <Card style={{ marginBottom: 20 }}>
            <SectionHeader title="System Status" subtitle={""} action={null} />
            <div style={{ display: "flex", gap: 14, flexWrap: "wrap" }}>
              {[
                ["Static Models",   (health as any).static_trained],
                ["Adaptive Models", (health as any).adaptive_trained],
                ["Regime Experiment",(health as any).regime_trained],
                ["Backtest",        (health as any).backtest_done],
              ].map(([lbl, ok]) => (
                <div key={lbl} style={{
                  background: ok ? "#052e1640" : "#1a1a2e",
                  border: `1px solid ${ok ? "#166534" : "#1e1e3a"}`,
                  borderRadius: 10, padding: "10px 16px",
                  display: "flex", alignItems: "center", gap: 8,
                }}>
                  <span>{ok ? "✅" : "⭕"}</span>
                  <span style={{ fontSize: 12, color: ok ? "#4ade80" : "#64748b" }}>{lbl}</span>
                </div>
              ))}
            </div>
          </Card>
        )}

        {/* All stocks table */}
        <Card>
          <SectionHeader
            title="All Stocks — Live Overview"
            subtitle={lastUpdate ? `Last updated ${lastUpdate}` : ""}
            action={
              <button onClick={reload} style={{
                background: "#1e1e3a", border: "1px solid #2d2d5a",
                borderRadius: 8, padding: "6px 14px",
                color: "#94a3b8", cursor: "pointer", fontSize: 12,
              }}>↻ Refresh</button>
            }
          />
          {stocksLoading ? (
            <div style={{ display: "flex", justifyContent: "center", padding: 32 }}><Spinner /></div>
          ) : (
            <div style={{ overflowX: "auto" }}>
              <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12 }}>
                <thead>
                  <tr style={{ borderBottom: "1px solid #1e1e3a" }}>
                    {["Ticker","Company","Price","Change","% Change","Volume","Signal"].map(h => (
                      <th key={h} style={{
                        padding: "8px 12px", color: "#475569", fontWeight: 500,
                        fontSize: 11, textAlign: h === "Ticker" || h === "Company" ? "left" : "right",
                        textTransform: "uppercase", letterSpacing: "0.4px",
                      }}>{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {stocks.map((s: any) => (
                    <tr key={s.ticker}
                      onClick={() => {
                        const c = COMPANIES.find((x: any) => x.ticker === s.ticker);
                        if (c) setSelected(c);
                      }}
                      style={{ borderBottom: "1px solid #0f0f1a", cursor: "pointer" }}
                      onMouseEnter={e => e.currentTarget.style.background = "#12122a"}
                      onMouseLeave={e => e.currentTarget.style.background = "transparent"}
                    >
                      <td style={{ padding: "9px 12px", fontFamily: "var(--font-mono)", color: "#a5b4fc", fontWeight: 600 }}>
                        {s.ticker.replace(".N0000", "")}
                      </td>
                      <td style={{ padding: "9px 12px", color: "#94a3b8", maxWidth: 200, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                        {s.company_name}
                      </td>
                      <td style={{ padding: "9px 12px", textAlign: "right", fontFamily: "var(--font-mono)", fontWeight: 600 }}>
                        {fmt(s.last_price)}
                      </td>
                      <td style={{ padding: "9px 12px", textAlign: "right", fontFamily: "var(--font-mono)", color: pctClr(s.change) }}>
                        {s.change >= 0 ? "+" : ""}{Number(s.change || 0).toFixed(2)}
                      </td>
                      <td style={{ padding: "9px 12px", textAlign: "right", fontFamily: "var(--font-mono)", color: pctClr(s.change_pct) }}>
                        {fmtPct(s.change_pct)}
                      </td>
                      <td style={{ padding: "9px 12px", textAlign: "right", color: "#64748b", fontFamily: "var(--font-mono)" }}>
                        {Number(s.volume || 0).toLocaleString()}
                      </td>
                      <td style={{ padding: "9px 12px", textAlign: "right" }}>
                        {s.prediction?.signal && (
                          <Badge variant={s.prediction.signal === "BUY" ? "buy" : "sell"}>
                            {s.prediction.signal}
                          </Badge>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}