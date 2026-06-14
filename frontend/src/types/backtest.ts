export interface BacktestMetrics {
  initial_capital: number;
  final_value: number;
  total_return: number;
  total_return_pct: number;
  win_rate: number;
  win_rate_pct: number;
  max_drawdown: number;
  max_drawdown_pct: number;
  sharpe_ratio: number;
  num_stocks?: number;
  num_trades?: number;
}

export interface BacktestResult {
  timestamp: string;
  aggregated_metrics: BacktestMetrics;
  detailed_results: Array<{
    ticker: string;
    metrics: BacktestMetrics;
  }>;
}