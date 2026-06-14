import { apiClient } from '@/lib/api';
import { BacktestResult } from '@/types/backtest';

export const backtestService = {
  async getResults(): Promise<{ status: string; results: BacktestResult }> {
    return await apiClient.get('/api/backtest/results');
  },
};