export interface ModelMetrics {
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  auc_roc: number | null;
  confusion_matrix: number[][];
}

export interface ModelInfo {
  model: string;
  model_id: string;
  type: 'static' | 'adaptive';
  accuracy: number;
  precision: number;
  recall: number;
  f1_score: number;
  auc_roc: number | null;
  confusion_matrix: number[][];
  plots?: {
    confusion_matrix: string;
    roc_curve: string;
    prediction_distribution: string;
    actual_vs_predicted: string;
  };
}

export interface ModelComparison {
  timestamp: string;
  static_models: ModelInfo[];
  adaptive_models: ModelInfo[];
  summary: {
    static_avg_f1: number;
    adaptive_avg_f1: number;
    best_static: ModelInfo | null;
    best_adaptive: ModelInfo | null;
  };
}

export interface PredictionRequest {
  ticker: string;
  model_id: string;
  recent_data: any;
}

export interface PredictionResponse {
  ticker: string;
  signal: 'BUY' | 'SELL';
  prediction_class: number;
  confidence: number;
  probability_buy: number;
  probability_sell: number;
  model_used: string;
  timestamp: string;
}