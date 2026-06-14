'use client';

import { useEffect, useState } from 'react';
import { AlertCircle, TrendingUp, Activity } from 'lucide-react';
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/Card';
import { Badge } from '@/components/ui/Badge';
import { marketService } from '@/services/marketService';
import { MarketCondition as MarketConditionType, Regime } from '@/types/market';

export function MarketCondition() {
  const [condition, setCondition] = useState<MarketConditionType | null>(null);
  const [regime, setRegime] = useState<Regime | null>(null);

  useEffect(() => {
    loadCondition();
  }, []);

  const loadCondition = async () => {
    try {
      const response = await marketService.getMarketCondition();
      setCondition(response.condition);
      setRegime(response.regime);
    } catch (error) {
      console.error('Failed to load condition:', error);
    }
  };

  const getConditionVariant = (cond: string) => {
    switch (cond) {
      case 'STABLE':
        return 'success';
      case 'MODERATE':
        return 'warning';
      case 'HIGH':
        return 'danger';
      default:
        return 'neutral';
    }
  };

  if (!condition) return null;

  return (
    <Card>
      <CardHeader>
        <CardTitle>Market Condition</CardTitle>
      </CardHeader>
      <CardContent>
        <div className="space-y-4">
          <div className="flex items-center justify-between p-4 bg-neutral-50 rounded-lg">
            <div className="flex items-center gap-3">
              <AlertCircle className="h-5 w-5 text-neutral-500" />
              <span className="text-sm font-medium text-neutral-700">Status</span>
            </div>
            <Badge variant={getConditionVariant(condition.condition)}>
              {condition.condition}
            </Badge>
          </div>

          <div className="flex items-center justify-between p-4 bg-neutral-50 rounded-lg">
            <div className="flex items-center gap-3">
              <Activity className="h-5 w-5 text-neutral-500" />
              <span className="text-sm font-medium text-neutral-700">Volatility</span>
            </div>
            <span className="text-sm font-semibold text-neutral-900">
              {(condition.volatility_pct || 0).toFixed(2)}%
            </span>
          </div>

          {regime && (
            <div className="flex items-center justify-between p-4 bg-neutral-50 rounded-lg">
              <div className="flex items-center gap-3">
                <TrendingUp className="h-5 w-5 text-neutral-500" />
                <span className="text-sm font-medium text-neutral-700">Regime</span>
              </div>
              <span className="text-sm font-semibold text-neutral-900">
                {regime.regime}
              </span>
            </div>
          )}

          <div className="pt-4 border-t border-neutral-200">
            <p className="text-sm text-neutral-600">{condition.description}</p>
          </div>
        </div>
      </CardContent>
    </Card>
  );
}