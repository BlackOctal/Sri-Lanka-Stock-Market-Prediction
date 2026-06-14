'use client';

import { useEffect, useState } from 'react';
import { TrendingUp, TrendingDown, Target, Activity } from 'lucide-react';
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/Card';
import { LoadingSpinner } from '@/components/ui/LoadingSpinner';
import { backtestService } from '@/services/backtestService';
import { BacktestMetrics } from '@/types/backtest';
import { formatCurrency, formatPercent } from '@/lib/utils';

export function PerformanceMetrics() {
  const [metrics, setMetrics] = useState<BacktestMetrics | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    loadData();
  }, []);

  const loadData = async () => {
    try {
      const response = await backtestService.getResults();
      setMetrics(response.results.aggregated_metrics);
      setLoading(false);
    } catch (error) {
      console.error('Failed to load backtest metrics:', error);
      setLoading(false);
    }
  };

  if (loading) {
    return (
      <Card>
        <CardContent>
          <LoadingSpinner />
        </CardContent>
      </Card>
    );
  }

  if (!metrics) {
    return (
      <Card>
        <CardContent>
          <p className="text-center text-neutral-500 py-8">No backtest data available</p>
        </CardContent>
      </Card>
    );
  }

  const metricCards = [
    {
      label: 'Initial Capital',
      value: formatCurrency(metrics.initial_capital),
      icon: Activity,
      color: 'text-blue-600',
      bg: 'bg-blue-50',
    },
    {
      label: 'Final Value',
      value: formatCurrency(metrics.final_value),
      icon: TrendingUp,
      color: 'text-green-600',
      bg: 'bg-green-50',
    },
    {
      label: 'Total Return',
      value: formatPercent(metrics.total_return_pct),
      icon: Target,
      color: metrics.total_return >= 0 ? 'text-green-600' : 'text-red-600',
      bg: metrics.total_return >= 0 ? 'bg-green-50' : 'bg-red-50',
    },
    {
      label: 'Win Rate',
      value: `${metrics.win_rate_pct.toFixed(2)}%`,
      icon: Activity,
      color: 'text-blue-600',
      bg: 'bg-blue-50',
    },
    {
      label: 'Max Drawdown',
      value: formatPercent(metrics.max_drawdown_pct),
      icon: TrendingDown,
      color: 'text-red-600',
      bg: 'bg-red-50',
    },
    {
      label: 'Sharpe Ratio',
      value: metrics.sharpe_ratio.toFixed(3),
      icon: Activity,
      color: 'text-purple-600',
      bg: 'bg-purple-50',
    },
  ];

  return (
    <Card>
      <CardHeader>
        <CardTitle>Backtest Performance Metrics</CardTitle>
        <p className="text-sm text-neutral-500 mt-1">
          Results from {metrics.num_stocks || 0} stocks
        </p>
      </CardHeader>
      <CardContent>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {metricCards.map((metric, idx) => {
            const Icon = metric.icon;
            return (
              <div key={idx} className="border border-neutral-200 rounded-lg p-4">
                <div className="flex items-center justify-between mb-2">
                  <span className="text-sm text-neutral-500">{metric.label}</span>
                  <div className={`p-2 rounded-lg ${metric.bg}`}>
                    <Icon className={`h-4 w-4 ${metric.color}`} />
                  </div>
                </div>
                <p className={`text-2xl font-semibold ${metric.color}`}>{metric.value}</p>
              </div>
            );
          })}
        </div>
      </CardContent>
    </Card>
  );
}