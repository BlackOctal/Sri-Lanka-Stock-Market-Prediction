import { apiClient } from '@/lib/api';
import { ModelComparison, PredictionRequest, PredictionResponse } from '@/types/model';

export const modelService = {
  async getComparison(): Promise<{ status: string; comparison: ModelComparison }> {
    return await apiClient.get('/api/models/comparison');
  },

  async predict(request: PredictionRequest): Promise<{ status: string; prediction: PredictionResponse }> {
    return await apiClient.post('/api/models/predict', request);
  },
};