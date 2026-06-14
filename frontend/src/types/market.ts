export interface StockData {
  ticker: string;
  company_name: string;
  last_price: number;
  change: number;
  change_pct: number;
  volume: number;
  turnover: number;
  timestamp: string;
  market_status: 'OPEN' | 'CLOSED';
  is_mock?: boolean;
}

export interface MarketCondition {
  condition: 'STABLE' | 'MODERATE' | 'HIGH' | 'UNKNOWN';
  volatility: number;
  volatility_pct: number;
  threshold_stable: number;
  threshold_moderate: number;
  description: string;
}

export interface Regime {
  regime: string;
  characteristics: string;
  start_date: string | null;
  end_date: string | null;
}

export interface MarketResponse {
  status: string;
  data: StockData[];
  source: string;
  count: number;
}