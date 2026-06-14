'use client';

import { useEffect, useState } from 'react';
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/Card';
import { Table } from '@/components/ui/Table';
import { LoadingSpinner } from '@/components/ui/LoadingSpinner';
import { modelService } from '@/services/modelService';
import { ModelInfo } from '@/types/model';

export function ModelComparison() {
  const [staticModels, setStaticModels] = useState<ModelInfo[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    loadData();
  }, []);

  const loadData = async () => {
    try {
      const response = await modelService.getComparison();
      setStaticModels(response.comparison.static_models);
      setLoading(false);
    } catch (error) {
      console.error('Failed to load models:', error);
      setLoading(false);
    }
  };

  const columns = [
    { key: 'model', label: 'Model', align: 'left' as const },
    {
      key: 'accuracy',
      label: 'Accuracy',
      align: 'right' as const,
      render: (value: number) => (
        <span className="font-medium">{(value * 100).toFixed(2)}%</span>
      ),
    },
    {
      key: 'precision',
      label: 'Precision',
      align: 'right' as const,
      render: (value: number) => value.toFixed(4),
    },
    {
      key: 'recall',
      label: 'Recall',
      align: 'right' as const,
      render: (value: number) => value.toFixed(4),
    },
    {
      key: 'f1_score',
      label: 'F1 Score',
      align: 'right' as const,
      render: (value: number) => (
        <span className="font-semibold text-primary-600">{value.toFixed(4)}</span>
      ),
    },
    {
      key: 'auc_roc',
      label: 'AUC-ROC',
      align: 'right' as const,
      render: (value: number | null) => (value ? value.toFixed(4) : 'N/A'),
    },
  ];

  return (
    <Card>
      <CardHeader>
        <CardTitle>Static Models Performance</CardTitle>
        <p className="text-sm text-neutral-500 mt-1">
          Trained on 2021-2023 data, evaluated on 2024 test set
        </p>
      </CardHeader>
      <CardContent>
        {loading ? <LoadingSpinner /> : <Table columns={columns} data={staticModels} />}
      </CardContent>
    </Card>
  );
}