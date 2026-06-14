'use client';

import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card';
import { Button } from '@/components/ui/Button';
import { RefreshCw } from 'lucide-react';

interface LiveMarketTableProps {
  stocks: any[];
  loading: boolean;
  onRefresh: () => void;
}

export default function LiveMarketTable({ stocks, loading, onRefresh }: LiveMarketTableProps) {
  return (
    <Card className="bg-card border-border">
      <CardHeader>
        <div className="flex items-center justify-between">
          <div>
            <CardTitle className="text-foreground">Live Market Data</CardTitle>
            <CardDescription>
              {stocks.length} stocks • Updated: {new Date().toLocaleTimeString()}
            </CardDescription>
          </div>
          <Button variant="outline" size="sm" onClick={onRefresh} disabled={loading}>
            <RefreshCw className={`h-4 w-4 mr-2 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </Button>
        </div>
      </CardHeader>
      <CardContent>
        <div className="overflow-x-auto">
          <table className="w-full">
            <thead>
              <tr className="border-b border-border">
                <th className="text-left py-3 px-4 text-sm font-medium text-muted-foreground">
                  Ticker
                </th>
                <th className="text-left py-3 px-4 text-sm font-medium text-muted-foreground">
                  Company
                </th>
                <th className="text-right py-3 px-4 text-sm font-medium text-muted-foreground">
                  Price
                </th>
                <th className="text-right py-3 px-4 text-sm font-medium text-muted-foreground">
                  Change %
                </th>
              </tr>
            </thead>
            <tbody>
              {stocks.map((stock) => (
                <tr key={stock.ticker} className="border-b border-border hover:bg-muted/50">
                  <td className="py-3 px-4 font-medium text-foreground">{stock.ticker}</td>
                  <td className="py-3 px-4 text-sm text-muted-foreground">
                    {stock.company_name}
                  </td>
                  <td className="py-3 px-4 text-right font-medium text-foreground">
                    Rs. {stock.last_price.toFixed(2)}
                  </td>
                  <td
                    className={`py-3 px-4 text-right font-medium ${
                      stock.change_pct >= 0 ? 'text-secondary' : 'text-destructive'
                    }`}
                  >
                    {stock.change_pct >= 0 ? '+' : ''}
                    {stock.change_pct.toFixed(2)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </CardContent>
    </Card>
  );
}