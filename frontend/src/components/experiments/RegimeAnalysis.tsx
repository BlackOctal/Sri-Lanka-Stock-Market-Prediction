'use client';

import { useEffect, useState } from 'react';
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/Card';
import { Table } from '@/components/ui/Table';
import { LoadingSpinner } from '@/components/ui/LoadingSpinner';
import { apiClient } from '@/lib/api';

export function RegimeAnalysis() {
  const [results, setResults] = useState<any>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    loadData();
  }, []);

  const loadData = async () => {
    try {
      const response = await apiClient.get<any>('/api/experiments/regime');
      setResults(response.results);
      setLoading(false);
    } catch (error) {
      console.error('Failed to load regime analysis:', error);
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

  if (!results?.regime_results) {
    return (
      <Card>
        <CardContent>
          <p className="text-center text-neutral-500 py-8">No regime data available</p>
        </CardContent>
      </Card>
    );
  }

  const regimeData = Object.entries(results.regime_results).map(
    ([regime, data]: [string, any]) => ({
      regime,
      accuracy: data.metrics?.accuracy || 0,
      f1_score: data.metrics?.f1_score || 0,
      samples: data.num_samples || 0,
      volatility: data.avg_volatility || 0,
    })
  );

  const columns = [
    { key: 'regime', label: 'Market Regime', align: 'left' as const },
    {
      key: 'accuracy',
      label: 'Accuracy',
      align: 'right' as const,
      render: (value: number) => `${(value * 100).toFixed(2)}%`,
    },
    {
      key: 'f1_score',
      label: 'F1 Score',
      align: 'right' as const,
      render: (value: number) => (
        <span className="font-semibold">{value.toFixed(4)}</span>
      ),
    },
    {
      key: 'samples',
      label: 'Samples',
      align: 'right' as const,
      render: (value: number) => value.toLocaleString(),
    },
    {
      key: 'volatility',
      label: 'Avg Volatility',
      align: 'right' as const,
      render: (value: number) => `${(value * 100).toFixed(2)}%`,
    },
  ];

  return (
    <Card>
      <CardHeader>
        <CardTitle>Regime Analysis</CardTitle>
        <p className="text-sm text-neutral-500 mt-1">
          Model performance across different market conditions
        </p>
      </CardHeader>
      <CardContent>
        <Table columns={columns} data={regimeData} />
        {results.conclusion && (
          <div className="mt-6 p-4 bg-blue-50 border border-blue-200 rounded-lg">
            <p className="text-sm text-blue-900">{results.conclusion}</p>
          </div>
        )}
      </CardContent>
    </Card>
  );
}