'use client';

import { useEffect, useState } from 'react';
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/Card';
import { modelService } from '@/services/modelService';
import { ModelInfo } from '@/types/model';
import Image from 'next/image';

export function VisualizationGallery() {
  const [models, setModels] = useState<ModelInfo[]>([]);

  useEffect(() => {
    loadData();
  }, []);

  const loadData = async () => {
    try {
      const response = await modelService.getComparison();
      setModels(response.comparison.static_models.filter((m) => m.plots));
    } catch (error) {
      console.error('Failed to load visualizations:', error);
    }
  };

  const API_BASE_URL = process.env.NEXT_PUBLIC_API_BASE_URL || 'http://localhost:5001';

  return (
    <div className="space-y-6">
      {models.map((model) => (
        <Card key={model.model_id}>
          <CardHeader>
            <CardTitle>{model.model}</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {model.plots?.confusion_matrix && (
                <div className="border border-neutral-200 rounded-lg overflow-hidden">
                  <img
                    src={`${API_BASE_URL}/results/${model.plots.confusion_matrix}`}
                    alt="Confusion Matrix"
                    className="w-full"
                  />
                  <p className="text-sm text-center text-neutral-600 py-2 bg-neutral-50">
                    Confusion Matrix
                  </p>
                </div>
              )}
              {model.plots?.roc_curve && (
                <div className="border border-neutral-200 rounded-lg overflow-hidden">
                  <img
                    src={`${API_BASE_URL}/results/${model.plots.roc_curve}`}
                    alt="ROC Curve"
                    className="w-full"
                  />
                  <p className="text-sm text-center text-neutral-600 py-2 bg-neutral-50">
                    ROC Curve
                  </p>
                </div>
              )}
            </div>
          </CardContent>
        </Card>
      ))}
    </div>
  );
}