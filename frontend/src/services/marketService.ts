import { apiClient } from '@/lib/api';
import { MarketResponse, MarketCondition, Regime } from '@/types/market';

export const marketService = {
  async getLiveData(): Promise<MarketResponse> {
    return await apiClient.get<MarketResponse>('/api/market/live');
  },

  async getMarketCondition(): Promise<{
    status: string;
    condition: MarketCondition;
    regime: Regime;
  }> {
    return await apiClient.get('/api/market/condition');
  },

  async refreshMarketData() {
    return await apiClient.post('/api/market/refresh');
  },
};