// components/ui/index.jsx — shared UI building blocks

"use client";

// ── Spinner ────────────────────────────────────────────────────────────────
export function Spinner({ size = 20, color = "#6366f1" }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none"
      style={{ animation: "spin 0.8s linear infinite" }}>
      <style>{`@keyframes spin{to{transform:rotate(360deg)}}`}</style>
      <circle cx="12" cy="12" r="10" stroke={color} strokeWidth="3" strokeOpacity="0.2" />
      <path d="M12 2a10 10 0 0 1 10 10" stroke={color} strokeWidth="3" strokeLinecap="round" />
    </svg>
  );
}

// ── Card ───────────────────────────────────────────────────────────────────
export function Card({ children, className = "", style = {} }) {
  return (
    <div style={{
      background: "#0d0d1e",
      border: "1px solid #1e1e3a",
      borderRadius: 16,
      padding: "20px 22px",
      ...style,
    }} className={className}>
      {children}
    </div>
  );
}

// ── Stat ───────────────────────────────────────────────────────────────────
export function Stat({ label, value, color = "#e2e8f0", sub }) {
  return (
    <div>
      <div style={{ fontSize: 10, color: "#475569", marginBottom: 3, textTransform: "uppercase", letterSpacing: "0.6px" }}>{label}</div>
      <div style={{ fontSize: 18, fontWeight: 700, color, fontFamily: "var(--font-mono)" }}>{value ?? "—"}</div>
      {sub && <div style={{ fontSize: 10, color: "#475569", marginTop: 2 }}>{sub}</div>}
    </div>
  );
}

// ── Badge ──────────────────────────────────────────────────────────────────
export function Badge({ children, variant = "default" }) {
  const styles = {
    default: { background: "#1e1e3a", color: "#94a3b8", border: "1px solid #2d2d5a" },
    buy:     { background: "#052e1680", color: "#4ade80", border: "1px solid #166534" },
    sell:    { background: "#2d070780", color: "#f87171", border: "1px solid #991b1b" },
    warn:    { background: "#78350f22", color: "#fbbf24", border: "1px solid #92400e" },
    info:    { background: "#1e3a5f33", color: "#60a5fa", border: "1px solid #1e40af" },
    stable:  { background: "#052e1680", color: "#4ade80", border: "1px solid #166534" },
    crisis:  { background: "#2d070780", color: "#f87171", border: "1px solid #991b1b" },
    recovery:{ background: "#451a0380", color: "#fbbf24", border: "1px solid #92400e" },
  };
  return (
    <span style={{
      ...styles[variant] || styles.default,
      borderRadius: 6, padding: "3px 9px",
      fontSize: 11, fontWeight: 600,
      display: "inline-flex", alignItems: "center", gap: 4,
    }}>
      {children}
    </span>
  );
}

// ── Section Header ─────────────────────────────────────────────────────────
export function SectionHeader({ title, subtitle, action }) {
  return (
    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: 20 }}>
      <div>
        <h2 style={{ fontSize: 20, fontWeight: 700, margin: 0, letterSpacing: "-0.4px", color: "#f1f5f9" }}>{title}</h2>
        {subtitle && <p style={{ fontSize: 12, color: "#64748b", margin: "4px 0 0" }}>{subtitle}</p>}
      </div>
      {action}
    </div>
  );
}

// ── Table ──────────────────────────────────────────────────────────────────
export function Table({ headers, rows, onRowClick }) {
  return (
    <div style={{ overflowX: "auto" }}>
      <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12 }}>
        <thead>
          <tr style={{ borderBottom: "1px solid #1e1e3a" }}>
            {headers.map((h) => (
              <th key={h.key || h} style={{
                padding: "9px 12px",
                textAlign: h.align || "left",
                color: "#475569", fontWeight: 500, fontSize: 11,
                textTransform: "uppercase", letterSpacing: "0.5px",
              }}>{h.label || h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i}
              onClick={() => onRowClick?.(row)}
              style={{
                borderBottom: "1px solid #0f0f20",
                cursor: onRowClick ? "pointer" : "default",
                transition: "background 0.1s",
              }}
              onMouseEnter={e => e.currentTarget.style.background = "#12122a"}
              onMouseLeave={e => e.currentTarget.style.background = "transparent"}
            >
              {row}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// ── Metric Card ────────────────────────────────────────────────────────────
export function MetricCard({ label, value, change, color = "#e2e8f0", icon }) {
  const isPos = parseFloat(change) > 0;
  return (
    <Card style={{ padding: "16px 18px" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start" }}>
        <div style={{ fontSize: 11, color: "#475569", textTransform: "uppercase", letterSpacing: "0.5px" }}>{label}</div>
        {icon && <span style={{ fontSize: 18, opacity: 0.6 }}>{icon}</span>}
      </div>
      <div style={{ fontSize: 24, fontWeight: 700, fontFamily: "var(--font-mono)", color, margin: "8px 0 4px" }}>
        {value}
      </div>
      {change !== undefined && (
        <div style={{ fontSize: 11, color: isPos ? "#4ade80" : "#f87171", fontFamily: "var(--font-mono)" }}>
          {isPos ? "↑" : "↓"} {Math.abs(parseFloat(change)).toFixed(2)}%
        </div>
      )}
    </Card>
  );
}

// ── Empty State ────────────────────────────────────────────────────────────
export function Empty({ message = "No data available", hint }) {
  return (
    <div style={{ textAlign: "center", padding: "40px 20px", color: "#475569" }}>
      <div style={{ fontSize: 32, marginBottom: 8 }}>📭</div>
      <div style={{ fontSize: 14, fontWeight: 500 }}>{message}</div>
      {hint && <div style={{ fontSize: 12, marginTop: 4, color: "#334155" }}>{hint}</div>}
    </div>
  );
}

// ── Error Box ──────────────────────────────────────────────────────────────
export function ErrorBox({ message }) {
  return (
    <div style={{
      background: "#1c0a0a", border: "1px solid #7f1d1d",
      borderRadius: 10, padding: "12px 16px",
      color: "#fca5a5", fontSize: 12,
    }}>
      ⚠ {message}
    </div>
  );
}

// ── Progress Bar ───────────────────────────────────────────────────────────
export function ProgressBar({ value, max = 1, color = "#6366f1", height = 6 }) {
  const pct = Math.min(100, (value / max) * 100);
  return (
    <div style={{ background: "#1e1e3a", borderRadius: 99, height, overflow: "hidden" }}>
      <div style={{
        width: `${pct}%`, height: "100%",
        background: color, borderRadius: 99,
        transition: "width 0.5s ease",
      }} />
    </div>
  );
}