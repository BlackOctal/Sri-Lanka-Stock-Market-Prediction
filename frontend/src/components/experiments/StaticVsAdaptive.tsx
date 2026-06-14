'use client';

import { useEffect, useState } from 'react';
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/Card';
import { LoadingSpinner } from '@/components/ui/LoadingSpinner';
import { apiClient } from '@/lib/api';

export function StaticVsAdaptive() {
  const [results, setResults] = useState<any>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    loadData();
  }, []);

  const loadData = async () => {
    try {
      const response = await apiClient.get<any>('/api/experiments/static-vs-adaptive');
      setResults(response.results);
      setLoading(false);
    } catch (error) {
      console.error('Failed to load experiment:', error);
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

  if (!results) {
    return (
      <Card>
        <CardContent>
          <p className="text-center text-neutral-500 py-8">No experiment data available</p>
        </CardContent>
      </Card>
    );
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle>Static vs Adaptive Models</CardTitle>
        <p className="text-sm text-neutral-500 mt-1">Comparison of training approaches</p>
      </CardHeader>
      <CardContent>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <div className="p-6 border border-neutral-200 rounded-lg">
            <h4 className="text-sm font-medium text-neutral-500 mb-2">Static Models</h4>
            <p className="text-3xl font-semibold text-neutral-900">
              {results.static_avg_f1?.toFixed(4) || 'N/A'}
            </p>
            <p className="text-sm text-neutral-500 mt-1">Average F1 Score</p>
          </div>

          <div className="p-6 border border-neutral-200 rounded-lg">
            <h4 className="text-sm font-medium text-neutral-500 mb-2">Adaptive Models</h4>
            <p className="text-3xl font-semibold text-neutral-900">
              {results.adaptive_avg_f1?.toFixed(4) || 'N/A'}
            </p>
            <p className="text-sm text-neutral-500 mt-1">Average F1 Score</p>
          </div>
        </div>

        {results.conclusion && (
          <div className="mt-6 p-4 bg-blue-50 border border-blue-200 rounded-lg">
            <p className="text-sm text-blue-900">{results.conclusion}</p>
          </div>
        )}
      </CardContent>
    </Card>
  );
}