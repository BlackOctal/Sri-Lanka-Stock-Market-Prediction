// src/lib/api.js
// Central API client — JavaScript version

const BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:5001/api";
const ROOT = BASE.replace("/api", "");

async function apiFetch(path, opts = {}) {
  try {
    const res = await fetch(`${BASE}${path}`, {
      headers: { "Content-Type": "application/json" },
      ...opts,
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.json();
  } catch (e) {
    // Only log non-404 errors to keep console clean
    if (!e.message?.includes("404")) {
      console.error(`API error [${path}]:`, e.message);
    }
    return { status: "error", message: e.message };
  }
}

const api = {
  // ── Dashboard ──────────────────────────────────────────────────────────
  /** All 20 live stocks with prices */
  getStocks: () => apiFetch("/dashboard/stocks"),

  /** Single stock quote + history + intraday */
  getStock: (ticker) => apiFetch(`/dashboard/stock/${ticker}`),

  /** Intraday tick data for today's price chart */
  getIntraday: (ticker, date) =>
    apiFetch(`/dashboard/intraday/${ticker}${date ? `?date=${date}` : ""}`),

  /** Historical OHLCV data */
  getHistory: (ticker, days = 30) =>
    apiFetch(`/dashboard/history/${ticker}?days=${days}`),

  /** ML prediction: ticker + date + optional current price */
  predict: (ticker, date, price) => {
    const params = new URLSearchParams({ ticker, date });
    if (price != null) params.set("price", String(price));
    return apiFetch(`/dashboard/predict?${params}`);
  },

  // ── Market ─────────────────────────────────────────────────────────────
  /** Live market with ML signals attached */
  getLiveMarket: () => apiFetch("/market/live"),

  /** Market condition: STABLE / MODERATE / HIGH volatility */
  getMarketCondition: () => apiFetch("/market/condition"),

  /** Force-clear cache and re-scrape */
  refreshMarket: () => apiFetch("/market/refresh", { method: "POST" }),

  // ── Models ─────────────────────────────────────────────────────────────
  /** All 6 model metrics (M1–M6) */
  getModelComparison: () => apiFetch("/models/comparison"),

  /** Best model by F1 score */
  getBestModel: () => apiFetch("/models/best"),

  /** Year-by-year adaptive training metrics */
  getAdaptiveResults: () => apiFetch("/models/adaptive-results"),

  /** List all trained models */
  listModels: () => apiFetch("/models/list"),

  // ── Regime Experiment ──────────────────────────────────────────────────
  /** Summary: best model per regime + delta vs baseline */
  getRegimeSummary: () => apiFetch("/regime/summary"),

  /** Full 25-row results table. Pass {regime, experiment, model} to filter */
  getRegimeComparison: (filters = {}) =>
    apiFetch(`/regime/comparison?${new URLSearchParams(filters)}`),

  /** Per-regime F1 pivot table */
  getRegimeBreakdown: () => apiFetch("/regime/breakdown"),

  /** Top features per regime from Random Forest */
  getRegimeFeatureImportance: (regime) =>
    apiFetch(`/regime/feature-importance${regime ? `?regime=${regime}` : ""}`),

  /** Stable/Recovery/Crisis row counts + BUY rates */
  getRegimeDistribution: () => apiFetch("/regime/distribution"),

  /** List of generated chart filenames */
  getRegimePlots: () => apiFetch("/regime/plots"),

  // ── Backtest ───────────────────────────────────────────────────────────
  /** Portfolio metrics + per-stock results */
  getBacktestResults: () => apiFetch("/backtest/results"),

  // ── Experiments ────────────────────────────────────────────────────────
  getRegimeAnalysis:   () => apiFetch("/experiments/regime"),
  getAblationStudy:    () => apiFetch("/experiments/ablation"),
  getStaticVsAdaptive: () => apiFetch("/experiments/static-vs-adaptive"),

  // ── Health ─────────────────────────────────────────────────────────────
  /** System health: which models are trained, backtest done, etc. */
  health: async () => {
    try {
      const res = await fetch(`${ROOT}/health`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return res.json();
    } catch (e) {
      return { status: "error", message: e.message };
    }
  },

  /** Direct URL for a regime plot image */
  plotUrl: (filename) => `${BASE}/regime/plots/${filename}`,
};

export default api;