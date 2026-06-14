// hooks/useApi.js — reusable data fetching hooks

"use client";
import { useState, useEffect, useCallback, useRef } from "react";
import api from "@/lib/api";

// Generic hook for any API call
export function useApi(fetchFn, deps = [], refreshInterval = null) {
  const [data, setData]       = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError]     = useState(null);
  const timerRef = useRef(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetchFn();
      if (res?.status === "error") setError(res.message);
      else setData(res);
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  }, deps); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    load();
    if (refreshInterval) {
      timerRef.current = setInterval(load, refreshInterval);
    }
    return () => {
      if (timerRef.current) clearInterval(timerRef.current);
    };
  }, [load, refreshInterval]);

  return { data, loading, error, reload: load };
}

// Specific hooks
export const useStocks     = (interval = 60000) =>
  useApi(() => api.getStocks(), [], interval);

export const useStock      = (ticker) =>
  useApi(() => api.getStock(ticker), [ticker]);

export const useIntraday   = (ticker, date) =>
  useApi(() => api.getIntraday(ticker, date), [ticker, date]);

export const useHistory    = (ticker, days = 30) =>
  useApi(() => api.getHistory(ticker, days), [ticker, days]);

export const useModels     = () =>
  useApi(() => api.getModelComparison(), []);

export const useBestModel  = () =>
  useApi(() => api.getBestModel(), []);

export const useAdaptive   = () =>
  useApi(() => api.getAdaptiveResults(), []);

export const useRegime     = () =>
  useApi(() => api.getRegimeSummary(), []);

export const useRegimeComparison = () =>
  useApi(() => api.getRegimeComparison(), []);

export const useRegimeFeatureImportance = (regime) =>
  useApi(() => api.getRegimeFeatureImportance(regime), [regime]);

export const useBacktest   = () =>
  useApi(() => api.getBacktestResults(), []);

export const useHealth     = () =>
  useApi(() => api.health(), []);

export const useMarketCondition = () =>
  useApi(() => api.getMarketCondition(), []);