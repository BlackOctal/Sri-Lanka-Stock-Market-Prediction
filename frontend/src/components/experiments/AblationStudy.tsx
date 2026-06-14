'use client';

import { useEffect, useState } from 'react';
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/Card';
import { LoadingSpinner } from '@/components/ui/LoadingSpinner';
import { apiClient } from '@/lib/api';

export function AblationStudy() {
  const [results, setResults] = useState<any>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    loadData();
  }, []);

  const loadData = async () => {
    try {
      const response = await apiClient.get<any>('/api/experiments/ablation');
      setResults(response.results);
      setLoading(false);
    } catch (error) {
      console.error('Failed to load ablation study:', error);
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
          <p className="text-center text-neutral-500 py-8">No ablation data available</p>
        </CardContent>
      </Card>
    );
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle>Volatility Feature Ablation</CardTitle>
        <p className="text-sm text-neutral-500 mt-1">
          Impact analysis of volatility features
        </p>
      </CardHeader>
      <CardContent>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <div className="border border-neutral-200 rounded-lg p-6">
            <h4 className="font-medium text-neutral-900 mb-4">With Volatility Features</h4>
            <div className="space-y-3">
              <div className="flex justify-between">
                <span className="text-sm text-neutral-600">Accuracy</span>
                <span className="text-sm font-medium">
                  {((results.with_volatility?.accuracy || 0) * 100).toFixed(2)}%
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-sm text-neutral-600">F1 Score</span>
                <span className="text-sm font-semibold text-primary-600">
                  {(results.with_volatility?.f1_score || 0).toFixed(4)}
                </span>
              </div>
            </div>
          </div>

          <div className="border border-neutral-200 rounded-lg p-6">
            <h4 className="font-medium text-neutral-900 mb-4">
              Without Volatility Features
            </h4>
            <div className="space-y-3">
              <div className="flex justify-between">
                <span className="text-sm text-neutral-600">Accuracy</span>
                <span className="text-sm font-medium">
                  {((results.without_volatility?.accuracy || 0) * 100).toFixed(2)}%
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-sm text-neutral-600">F1 Score</span>
                <span className="text-sm font-medium">
                  {(results.without_volatility?.f1_score || 0).toFixed(4)}
                </span>
              </div>
            </div>
          </div>
        </div>

        <div className="mt-6 p-4 bg-green-50 border border-green-200 rounded-lg">
          <p className="text-sm font-medium text-green-900">
            Impact: {(results.f1_impact_pct || 0).toFixed(2)}% improvement
          </p>
        </div>

        {results.conclusion && (
          <div className="mt-4 p-4 bg-blue-50 border border-blue-200 rounded-lg">
            <p className="text-sm text-blue-900">{results.conclusion}</p>
          </div>
        )}
      </CardContent>
    </Card>
  );
}