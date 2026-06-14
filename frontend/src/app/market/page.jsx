"use client";
// app/market/page.jsx — Full Live Market Page

import { useState } from "react";
import { useStocks, useMarketCondition } from "@/hooks/useApi";
import { Card, Badge, Spinner, SectionHeader, Empty } from "@/components/ui";
import api from "@/lib/api";

const fmt    = (n) => n != null ? `Rs. ${Number(n).toLocaleString("en-LK",{minimumFractionDigits:2,maximumFractionDigits:2})}` : "—";
const fmtPct = (n) => n != null ? `${n>0?"+":""}${Number(n).toFixed(2)}%` : "—";
const pctClr = (n) => n>0?"#22c55e":n<0?"#ef4444":"#64748b";

export default function MarketPage() {
  const { data: stocksRes, loading, reload } = useStocks(30000);
  const { data: condRes }                    = useMarketCondition();
  const [sort, setSort]   = useState("ticker");
  const [sortDir, setSortDir] = useState(1);
  const [search, setSearch]   = useState("");
  const [refreshing, setRefreshing] = useState(false);

  const stocks  = stocksRes?.data || [];
  const isMock  = stocksRes?.is_mock || false;
  const condition = condRes?.condition || {};
  const regime    = condRes?.regime    || {};

  const advancing = stocks.filter(s => (s.change_pct||0) > 0).length;
  const declining = stocks.filter(s => (s.change_pct||0) < 0).length;

  function toggleSort(col) {
    if (sort === col) setSortDir(d => -d);
    else { setSort(col); setSortDir(-1); }
  }

  async function forceRefresh() {
    setRefreshing(true);
    await api.refreshMarket();
    await reload();
    setRefreshing(false);
  }

  const filtered = stocks
    .filter(s => !search || s.ticker.toLowerCase().includes(search.toLowerCase()) ||
      s.company_name?.toLowerCase().includes(search.toLowerCase()))
    .sort((a, b) => {
      const va = a[sort] ?? 0, vb = b[sort] ?? 0;
      return (va < vb ? -1 : va > vb ? 1 : 0) * sortDir;
    });

  const SortTh = ({ col, label, align = "right" }) => (
    <th
      onClick={() => toggleSort(col)}
      style={{
        padding: "9px 12px", color: sort === col ? "#a5b4fc" : "#475569",
        fontWeight: 500, fontSize: 11, cursor: "pointer",
        textAlign: align, userSelect: "none",
        textTransform: "uppercase", letterSpacing: "0.4px",
      }}
    >
      {label} {sort === col ? (sortDir === -1 ? "↓" : "↑") : ""}
    </th>
  );

  return (
    <div style={{ maxWidth: 1200, margin: "0 auto", padding: "28px 24px" }}>
      <SectionHeader
        title="Live Market Overview"
        subtitle="Colombo Stock Exchange · Auto-refreshes every 30 seconds"
        action={
          <button onClick={forceRefresh} disabled={refreshing}
            style={{
              background: "#1e1e3a", border: "1px solid #2d2d5a",
              borderRadius: 8, padding: "7px 16px",
              color: refreshing ? "#475569" : "#94a3b8",
              cursor: refreshing ? "not-allowed" : "pointer", fontSize: 12,
            }}>
            {refreshing ? "Refreshing..." : "↻ Force Refresh"}
          </button>
        }
      />

      {isMock && (
        <div style={{
          background: "#78350f22", border: "1px solid #92400e", borderRadius: 10,
          padding: "10px 16px", marginBottom: 18, fontSize: 12, color: "#fbbf24",
        }}>
          ⚠ Simulated prices — CSE API unavailable. Using last known values.
        </div>
      )}

      {/* Top stats */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(5,1fr)", gap: 14, marginBottom: 22 }}>
        {[
          ["Total Stocks",  stocks.length, "#e2e8f0"],
          ["Advancing",     advancing,     "#22c55e"],
          ["Declining",     declining,     "#ef4444"],
          ["Market Status", condition.condition || "—", condition.condition === "STABLE" ? "#22c55e" : condition.condition === "HIGH" ? "#ef4444" : "#f59e0b"],
          ["Regime",        regime.regime || "—", "#a5b4fc"],
        ].map(([lbl, val, color]) => (
          <Card key={lbl} style={{ padding: "16px 18px" }}>
            <div style={{ fontSize: 10, color: "#475569", textTransform: "uppercase", letterSpacing: "0.5px", marginBottom: 6 }}>{lbl}</div>
            <div style={{ fontSize: 20, fontWeight: 700, color, fontFamily: "var(--font-mono)" }}>{val}</div>
          </Card>
        ))}
      </div>

      {/* Market condition detail */}
      {condition.condition && (
        <Card style={{ marginBottom: 22 }}>
          <div style={{ display: "flex", gap: 28, flexWrap: "wrap" }}>
            <div>
              <div style={{ fontSize: 10, color: "#475569", marginBottom: 4 }}>CONDITION</div>
              <Badge variant={condition.condition === "STABLE" ? "stable" : condition.condition === "HIGH" ? "crisis" : "recovery"}>
                {condition.condition}
              </Badge>
            </div>
            {condition.volatility_pct != null && (
              <div>
                <div style={{ fontSize: 10, color: "#475569", marginBottom: 4 }}>VOLATILITY</div>
                <div style={{ fontSize: 14, fontWeight: 600, fontFamily: "var(--font-mono)", color: "#f59e0b" }}>
                  {condition.volatility_pct?.toFixed(3)}%
                </div>
              </div>
            )}
            {condition.description && (
              <div>
                <div style={{ fontSize: 10, color: "#475569", marginBottom: 4 }}>DESCRIPTION</div>
                <div style={{ fontSize: 12, color: "#94a3b8" }}>{condition.description}</div>
              </div>
            )}
            {regime.characteristics && (
              <div>
                <div style={{ fontSize: 10, color: "#475569", marginBottom: 4 }}>REGIME</div>
                <div style={{ fontSize: 12, color: "#a5b4fc" }}>{regime.characteristics}</div>
              </div>
            )}
          </div>
        </Card>
      )}

      {/* Search */}
      <div style={{ marginBottom: 14 }}>
        <input
          placeholder="Search company or ticker..."
          value={search}
          onChange={e => setSearch(e.target.value)}
          style={{
            background: "#0d0d1e", border: "1px solid #1e1e3a",
            borderRadius: 10, padding: "9px 16px",
            color: "#e2e8f0", fontSize: 13, outline: "none", width: 280,
          }}
        />
      </div>

      {/* Full table */}
      <Card>
        {loading ? (
          <div style={{ display: "flex", justifyContent: "center", padding: 40 }}><Spinner /></div>
        ) : filtered.length === 0 ? (
          <Empty message="No stocks found" />
        ) : (
          <div style={{ overflowX: "auto" }}>
            <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12 }}>
              <thead>
                <tr style={{ borderBottom: "1px solid #1e1e3a" }}>
                  <SortTh col="ticker"      label="Ticker"  align="left" />
                  <th style={{ padding:"9px 12px", color:"#475569", fontWeight:500, fontSize:11, textAlign:"left" }}>Company</th>
                  <SortTh col="last_price"  label="Price" />
                  <SortTh col="change"      label="Change" />
                  <SortTh col="change_pct"  label="% Change" />
                  <SortTh col="open"        label="Open" />
                  <SortTh col="high"        label="High" />
                  <SortTh col="low"         label="Low" />
                  <SortTh col="volume"      label="Volume" />
                  <SortTh col="turnover"    label="Turnover" />
                  <th style={{ padding:"9px 12px", color:"#475569", fontWeight:500, fontSize:11, textAlign:"right" }}>Signal</th>
                </tr>
              </thead>
              <tbody>
                {filtered.map(s => (
                  <tr key={s.ticker}
                    style={{ borderBottom: "1px solid #0f0f1a", cursor: "pointer" }}
                    onMouseEnter={e => e.currentTarget.style.background = "#12122a"}
                    onMouseLeave={e => e.currentTarget.style.background = "transparent"}
                    onClick={() => window.location.href = `/predict?ticker=${s.ticker}`}
                  >
                    <td style={{ padding:"9px 12px", fontFamily:"var(--font-mono)", color:"#a5b4fc", fontWeight:600 }}>
                      {s.ticker.replace(".N0000","")}
                    </td>
                    <td style={{ padding:"9px 12px", color:"#94a3b8", maxWidth:200, overflow:"hidden", textOverflow:"ellipsis", whiteSpace:"nowrap" }}>
                      {s.company_name}
                    </td>
                    <td style={{ padding:"9px 12px", textAlign:"right", fontFamily:"var(--font-mono)", fontWeight:600 }}>
                      {fmt(s.last_price)}
                    </td>
                    <td style={{ padding:"9px 12px", textAlign:"right", fontFamily:"var(--font-mono)", color:pctClr(s.change) }}>
                      {s.change>=0?"+":""}{Number(s.change||0).toFixed(2)}
                    </td>
                    <td style={{ padding:"9px 12px", textAlign:"right", fontFamily:"var(--font-mono)", color:pctClr(s.change_pct), fontWeight:600 }}>
                      {fmtPct(s.change_pct)}
                    </td>
                    <td style={{ padding:"9px 12px", textAlign:"right", color:"#64748b", fontFamily:"var(--font-mono)" }}>
                      {fmt(s.open)}
                    </td>
                    <td style={{ padding:"9px 12px", textAlign:"right", color:"#22c55e", fontFamily:"var(--font-mono)" }}>
                      {fmt(s.high)}
                    </td>
                    <td style={{ padding:"9px 12px", textAlign:"right", color:"#ef4444", fontFamily:"var(--font-mono)" }}>
                      {fmt(s.low)}
                    </td>
                    <td style={{ padding:"9px 12px", textAlign:"right", color:"#64748b", fontFamily:"var(--font-mono)" }}>
                      {Number(s.volume||0).toLocaleString()}
                    </td>
                    <td style={{ padding:"9px 12px", textAlign:"right", color:"#64748b", fontFamily:"var(--font-mono)" }}>
                      {s.turnover ? `Rs.${(s.turnover/1e6).toFixed(2)}M` : "—"}
                    </td>
                    <td style={{ padding:"9px 12px", textAlign:"right" }}>
                      {s.prediction?.signal && (
                        <Badge variant={s.prediction.signal==="BUY"?"buy":"sell"}>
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
  );
}