'use client';

import { Card, CardContent } from '@/components/ui/Card';
import { TrendingUp, TrendingDown, Activity } from 'lucide-react';

interface MarketOverviewProps {
  stocks: any[];
}

export default function MarketOverview({ stocks }: MarketOverviewProps) {
  const advancing = stocks.filter((s) => s.change_pct > 0).length;
  const declining = stocks.filter((s) => s.change_pct < 0).length;

  const cards = [
    {
      title: 'Total Stocks',
      value: stocks.length,
      icon: Activity,
      color: 'text-primary',
      bgColor: 'bg-primary/10',
      borderColor: 'border-primary/30',
    },
    {
      title: 'Advancing',
      value: advancing,
      icon: TrendingUp,
      color: 'text-secondary',
      bgColor: 'bg-secondary/10',
      borderColor: 'border-secondary/30',
    },
    {
      title: 'Declining',
      value: declining,
      icon: TrendingDown,
      color: 'text-destructive',
      bgColor: 'bg-destructive/10',
      borderColor: 'border-destructive/30',
    },
  ];

  return (
    <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
      {cards.map((card, idx) => {
        const Icon = card.icon;
        return (
          <Card key={idx} className={`bg-card border ${card.borderColor}`}>
            <CardContent className="p-6">
              <div className="flex items-center justify-between">
                <div>
                  <p className="text-sm font-medium text-muted-foreground">{card.title}</p>
                  <p className={`text-4xl font-bold mt-2 ${card.color}`}>{card.value}</p>
                </div>
                <div className={`p-4 rounded-lg ${card.bgColor}`}>
                  <Icon className={`h-8 w-8 ${card.color}`} />
                </div>
              </div>
            </CardContent>
          </Card>
        );
      })}
    </div>
  );
}