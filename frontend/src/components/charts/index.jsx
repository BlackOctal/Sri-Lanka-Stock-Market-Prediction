// components/charts/index.jsx — pure SVG charts, zero dependencies

"use client";
import { useMemo } from "react";

const MONO = "'DM Mono', 'Courier New', monospace";

// ── LineChart ──────────────────────────────────────────────────────────────
export function LineChart({ data, xKey = "time", yKey = "price",
  width = "100%", height = 220, color, extraLine }) {

  const pts = data?.filter(d => d[yKey] != null) || [];
  if (pts.length < 2) return <NoData height={height} />;

  const W = 560, H = height;
  const PAD = { top: 16, right: 16, bottom: 28, left: 52 };
  const cW = W - PAD.left - PAD.right;
  const cH = H - PAD.top - PAD.bottom;

  const vals = pts.map(d => d[yKey]);
  const minV = Math.min(...vals), maxV = Math.max(...vals);
  const rng  = maxV - minV || 1;

  const trend = vals[vals.length - 1] >= vals[0] ? "#22c55e" : "#ef4444";
  const fill  = color || trend;

  const sx = (i) => PAD.left + (i / (pts.length - 1)) * cW;
  const sy = (v) => PAD.top  + cH - ((v - minV) / rng) * cH;

  const poly = pts.map((d, i) => `${sx(i)},${sy(d[yKey])}`).join(" ");

  // Y labels
  const yTicks = [0, 0.25, 0.5, 0.75, 1].map(t => ({
    v: minV + t * rng, y: PAD.top + cH * (1 - t),
  }));

  // X labels — up to 6 evenly spaced
  const step  = Math.max(1, Math.floor(pts.length / 5));
  const xLabs = pts.filter((_, i) => i % step === 0 || i === pts.length - 1);

  // Extra horizontal line (predicted price etc)
  const extraY = extraLine != null ? sy(extraLine) : null;

  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width, height }}>
      <defs>
        <linearGradient id={`lg${fill.replace("#","")}`} x1="0" x2="0" y1="0" y2="1">
          <stop offset="0%"   stopColor={fill} stopOpacity="0.22" />
          <stop offset="100%" stopColor={fill} stopOpacity="0.02" />
        </linearGradient>
      </defs>

      {/* Grid */}
      {yTicks.map((t, i) => (
        <g key={i}>
          <line x1={PAD.left} x2={W - PAD.right} y1={t.y} y2={t.y}
            stroke="#1e1e3a" strokeWidth="1" />
          <text x={PAD.left - 6} y={t.y + 4} textAnchor="end"
            fontSize="10" fill="#475569" fontFamily={MONO}>
            {t.v.toFixed(2)}
          </text>
        </g>
      ))}

      {/* Area */}
      <polygon
        points={`${PAD.left},${PAD.top + cH} ${poly} ${W - PAD.right},${PAD.top + cH}`}
        fill={`url(#lg${fill.replace("#","")})`}
      />

      {/* Line */}
      <polyline points={poly} fill="none" stroke={fill}
        strokeWidth="2.2" strokeLinejoin="round" />

      {/* Extra line */}
      {extraY !== null && (
        <>
          <line x1={PAD.left} x2={W - PAD.right} y1={extraY} y2={extraY}
            stroke="#f59e0b" strokeWidth="1.5" strokeDasharray="5,4" />
          <text x={W - PAD.right - 4} y={extraY - 5} textAnchor="end"
            fontSize="10" fill="#f59e0b" fontFamily={MONO}>
            Predicted
          </text>
        </>
      )}

      {/* Last price dot */}
      <circle cx={sx(pts.length - 1)} cy={sy(vals[vals.length - 1])}
        r="4.5" fill={fill} />

      {/* X labels */}
      {xLabs.map((d, i) => {
        const idx = pts.indexOf(d);
        return (
          <text key={i} x={sx(idx)} y={H - 5} textAnchor="middle"
            fontSize="9" fill="#475569" fontFamily={MONO}>
            {String(d[xKey]).slice(0, 5)}
          </text>
        );
      })}
    </svg>
  );
}

// ── BarChart ───────────────────────────────────────────────────────────────
export function BarChart({ data, xKey, yKey, color = "#6366f1",
  width = "100%", height = 200, showValues = true }) {

  if (!data?.length) return <NoData height={height} />;
  const W = 560, H = height;
  const PAD = { top: 20, right: 16, bottom: 36, left: 48 };
  const cW  = W - PAD.left - PAD.right;
  const cH  = H - PAD.top  - PAD.bottom;

  const vals = data.map(d => d[yKey]);
  const maxV = Math.max(...vals) * 1.1 || 1;
  const bW   = cW / data.length * 0.7;
  const gap  = cW / data.length;

  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width, height }}>
      {/* Y grid */}
      {[0, 0.5, 1].map((t, i) => {
        const y = PAD.top + cH * (1 - t);
        return (
          <g key={i}>
            <line x1={PAD.left} x2={W - PAD.right} y1={y} y2={y}
              stroke="#1e1e3a" strokeWidth="1" />
            <text x={PAD.left - 6} y={y + 4} textAnchor="end"
              fontSize="10" fill="#475569" fontFamily={MONO}>
              {(maxV * t).toFixed(3)}
            </text>
          </g>
        );
      })}

      {data.map((d, i) => {
        const x = PAD.left + i * gap + (gap - bW) / 2;
        const bH = (d[yKey] / maxV) * cH;
        const y  = PAD.top + cH - bH;
        const c  = Array.isArray(color) ? color[i % color.length] : color;
        return (
          <g key={i}>
            <rect x={x} y={y} width={bW} height={bH} rx="4"
              fill={c} opacity="0.88" />
            {showValues && (
              <text x={x + bW / 2} y={y - 4} textAnchor="middle"
                fontSize="9" fill="#94a3b8" fontFamily={MONO}>
                {d[yKey]?.toFixed(3)}
              </text>
            )}
            <text x={x + bW / 2} y={H - 8} textAnchor="middle"
              fontSize="9" fill="#475569" fontFamily={MONO}>
              {String(d[xKey]).slice(0, 10)}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

// ── GroupedBarChart ────────────────────────────────────────────────────────
export function GroupedBarChart({ groups, metrics, colors, width = "100%", height = 220 }) {
  if (!groups?.length) return <NoData height={height} />;
  const W = 600, H = height;
  const PAD = { top: 20, right: 16, bottom: 36, left: 48 };
  const cW  = W - PAD.left - PAD.right;
  const cH  = H - PAD.top  - PAD.bottom;
  const allVals = groups.flatMap(g => metrics.map(m => g[m] || 0));
  const maxV = Math.max(...allVals) * 1.1 || 1;
  const groupW = cW / groups.length;
  const bW = groupW / (metrics.length + 1);

  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width, height }}>
      {[0, 0.5, 1].map((t, i) => {
        const y = PAD.top + cH * (1 - t);
        return (
          <g key={i}>
            <line x1={PAD.left} x2={W - PAD.right} y1={y} y2={y}
              stroke="#1e1e3a" strokeWidth="1" />
            <text x={PAD.left - 6} y={y + 4} textAnchor="end"
              fontSize="10" fill="#475569" fontFamily={MONO}>
              {(maxV * t).toFixed(2)}
            </text>
          </g>
        );
      })}
      {groups.map((g, gi) => (
        <g key={gi}>
          {metrics.map((m, mi) => {
            const x  = PAD.left + gi * groupW + (mi + 0.5) * bW;
            const bH = ((g[m] || 0) / maxV) * cH;
            const y  = PAD.top + cH - bH;
            return (
              <g key={mi}>
                <rect x={x} y={y} width={bW * 0.85} height={bH} rx="3"
                  fill={colors[mi] || "#6366f1"} opacity="0.88" />
                <text x={x + bW * 0.42} y={y - 3} textAnchor="middle"
                  fontSize="8" fill="#94a3b8" fontFamily={MONO}>
                  {(g[m] || 0).toFixed(2)}
                </text>
              </g>
            );
          })}
          <text x={PAD.left + gi * groupW + groupW / 2} y={H - 8}
            textAnchor="middle" fontSize="9" fill="#64748b" fontFamily={MONO}>
            {g.name || g.label || gi}
          </text>
        </g>
      ))}
      {/* Legend */}
      {metrics.map((m, i) => (
        <g key={i}>
          <rect x={PAD.left + i * 80} y={4} width={10} height={10} rx="2"
            fill={colors[i] || "#6366f1"} />
          <text x={PAD.left + i * 80 + 14} y={13} fontSize="9" fill="#64748b" fontFamily={MONO}>
            {m}
          </text>
        </g>
      ))}
    </svg>
  );
}

// ── DonutChart ─────────────────────────────────────────────────────────────
export function DonutChart({ data, width = 200, height = 200 }) {
  const total  = data.reduce((s, d) => s + d.value, 0);
  const cx = width / 2, cy = height / 2;
  const R = Math.min(width, height) * 0.38;
  const r = R * 0.58;

  let angle = -Math.PI / 2;
  const slices = data.map(d => {
    const sweep = (d.value / total) * 2 * Math.PI;
    const x1 = cx + R * Math.cos(angle);
    const y1 = cy + R * Math.sin(angle);
    angle += sweep;
    const x2 = cx + R * Math.cos(angle);
    const y2 = cy + R * Math.sin(angle);
    const lx = cx + (R + 18) * Math.cos(angle - sweep / 2);
    const ly = cy + (R + 18) * Math.sin(angle - sweep / 2);
    return { ...d, x1, y1, x2, y2, lx, ly, sweep, large: sweep > Math.PI ? 1 : 0 };
  });

  return (
    <svg viewBox={`0 0 ${width} ${height}`} style={{ width, height }}>
      {slices.map((s, i) => (
        <path key={i}
          d={`M ${cx},${cy} L ${s.x1},${s.y1} A ${R},${R} 0 ${s.large},1 ${s.x2},${s.y2} Z`}
          fill={s.color} opacity="0.9"
        />
      ))}
      <circle cx={cx} cy={cy} r={r} fill="#0d0d1e" />
      <text x={cx} y={cy - 6} textAnchor="middle" fontSize="13"
        fontWeight="700" fill="#f1f5f9" fontFamily={MONO}>{total.toLocaleString()}</text>
      <text x={cx} y={cy + 12} textAnchor="middle" fontSize="9"
        fill="#64748b">Total rows</text>
    </svg>
  );
}

// ── Heatmap ────────────────────────────────────────────────────────────────
export function Heatmap({ rows, cols, values, width = "100%", height = 200 }) {
  if (!rows?.length || !cols?.length) return <NoData height={height} />;
  const W = 580, H = height;
  const cw = (W - 150) / cols.length;
  const ch = (H - 30)  / rows.length;

  function valToColor(v) {
    if (v == null) return "#1a1a2e";
    const t = Math.max(0, Math.min(1, v / 0.7));
    const r = Math.round(220 * t + 20 * (1-t));
    const g = Math.round(180 * t + 20 * (1-t));
    const b = Math.round(20  * t + 40 * (1-t));
    return `rgb(${r},${g},${b})`;
  }

  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width, height }}>
      {rows.map((row, ri) => (
        <text key={ri} x={145} y={30 + ri * ch + ch * 0.6}
          textAnchor="end" fontSize="9" fill="#64748b" fontFamily={MONO}>
          {row.slice(0, 18)}
        </text>
      ))}
      {cols.map((col, ci) => (
        <text key={ci} x={150 + ci * cw + cw / 2} y={14}
          textAnchor="middle" fontSize="9" fill="#64748b" fontFamily={MONO}>
          {col}
        </text>
      ))}
      {rows.map((row, ri) =>
        cols.map((col, ci) => {
          const v   = values?.[ri]?.[ci];
          const bgC = valToColor(v);
          const tc  = v > 0.4 ? "#fff" : "#94a3b8";
          return (
            <g key={`${ri}-${ci}`}>
              <rect x={150 + ci * cw} y={20 + ri * ch}
                width={cw - 2} height={ch - 2} rx="3" fill={bgC} />
              {v != null && (
                <text x={150 + ci * cw + cw / 2} y={20 + ri * ch + ch * 0.62}
                  textAnchor="middle" fontSize="9" fill={tc} fontFamily={MONO}
                  fontWeight="700">
                  {v.toFixed(3)}
                </text>
              )}
            </g>
          );
        })
      )}
    </svg>
  );
}

function NoData({ height = 120 }) {
  return (
    <div style={{ height, display: "flex", alignItems: "center", justifyContent: "center",
      color: "#334155", fontSize: 12 }}>
      No chart data
    </div>
  );
}