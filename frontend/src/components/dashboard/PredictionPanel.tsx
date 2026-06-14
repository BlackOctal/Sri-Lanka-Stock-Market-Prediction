'use client';

import { useState } from 'react';
import { ArrowUpCircle, ArrowDownCircle } from 'lucide-react';
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/Card';
import { Button } from '@/components/ui/Button';
import { Badge } from '@/components/ui/Badge';
import { modelService } from '@/services/modelService';
import { PredictionResponse } from '@/types/model';

export function PredictionPanel() {
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [loading, setLoading] = useState(false);

  const getPrediction = async () => {
    setLoading(true);
    try {
      // This is a demo - you'd need actual stock data
      const response = await modelService.predict({
        ticker: 'JKH.N0000',
        model_id: 'M2',
        recent_data: [],
      });
      setPrediction(response.prediction);
    } catch (error) {
      console.error('Prediction failed:', error);
    } finally {
      setLoading(false);
    }
  };

  return (
    <Card>
      <CardHeader>
        <CardTitle>Prediction Engine</CardTitle>
      </CardHeader>
      <CardContent>
        <div className="space-y-4">
          {prediction ? (
            <>
              <div className="text-center py-6">
                {prediction.signal === 'BUY' ? (
                  <ArrowUpCircle className="h-16 w-16 text-green-600 mx-auto mb-4" />
                ) : (
                  <ArrowDownCircle className="h-16 w-16 text-red-600 mx-auto mb-4" />
                )}
                <Badge
                  variant={prediction.signal === 'BUY' ? 'success' : 'danger'}
                  className="text-lg px-4 py-2"
                >
                  {prediction.signal}
                </Badge>
                <p className="text-sm text-neutral-500 mt-4">
                  Confidence: {(prediction.confidence * 100).toFixed(1)}%
                </p>
              </div>

              <div className="grid grid-cols-2 gap-4 pt-4 border-t border-neutral-200">
                <div className="text-center">
                  <p className="text-xs text-neutral-500">Buy Probability</p>
                  <p className="text-lg font-semibold text-neutral-900">
                    {(prediction.probability_buy * 100).toFixed(1)}%
                  </p>
                </div>
                <div className="text-center">
                  <p className="text-xs text-neutral-500">Sell Probability</p>
                  <p className="text-lg font-semibold text-neutral-900">
                    {(prediction.probability_sell * 100).toFixed(1)}%
                  </p>
                </div>
              </div>

              <p className="text-xs text-neutral-500 text-center">
                Model: {prediction.model_used}
              </p>
            </>
          ) : (
            <div className="text-center py-8">
              <p className="text-sm text-neutral-500 mb-4">
                Click to generate prediction for sample stock
              </p>
              <Button onClick={getPrediction} disabled={loading}>
                {loading ? 'Processing...' : 'Get Prediction'}
              </Button>
            </div>
          )}
        </div>
      </CardContent>
    </Card>
  );
}