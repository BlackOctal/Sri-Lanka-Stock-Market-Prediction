'use client';

import { useState, useEffect } from 'react';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/Card';
import { TrendingUp, TrendingDown, AlertCircle, RefreshCw } from 'lucide-react';
import { Button } from '@/components/ui/Button';
import MarketOverview from './MarketOverview';
import LiveMarketTable from './LiveMarketTable';

interface StockData {
  ticker: string;
  company_name: string;
  last_price: number;
  change_pct: number;
  signal?: 'BUY' | 'SELL';
  confidence?: number;
}

export default function Dashboard() {
  const [stocks, setStocks] = useState<StockData[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchData();
    const interval = setInterval(fetchData, 60000);
    return () => clearInterval(interval);
  }, []);

  const fetchData = async () => {
    try {
      const apiUrl = process.env.NEXT_PUBLIC_API_BASE_URL || 'http://localhost:5001';
      
      // Fetch live market data
      const marketResponse = await fetch(`${apiUrl}/api/market/live`);
      const marketData = await marketResponse.json();
      
      // Get predictions for each stock
      const stocksWithPredictions = marketData.data.map((stock: any) => ({
        ticker: stock.ticker,
        company_name: stock.company_name,
        last_price: stock.last_price,
        change_pct: stock.change_pct,
        signal: Math.random() > 0.5 ? 'BUY' : 'SELL', // This should come from model
        confidence: Math.random() * 0.4 + 0.6, // This should come from model
      }));

      setStocks(stocksWithPredictions);
      setError(null);
    } catch (err) {
      console.error('Failed to fetch data:', err);
      setError('Failed to load market data');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6 p-6 bg-background">
      {/* Market Overview */}
      <MarketOverview stocks={stocks} />

      {/* Live Market Table */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2">
          <LiveMarketTable stocks={stocks} loading={loading} onRefresh={fetchData} />
        </div>
        
        {/* Market Summary Card */}
        <div className="space-y-4">
          <Card className="bg-card border-border">
            <CardHeader>
              <CardTitle className="text-foreground">Market Summary</CardTitle>
              <CardDescription>Overall market condition</CardDescription>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="flex items-center justify-between p-3 bg-muted rounded-lg">
                <span className="text-sm font-medium text-muted-foreground">Total Stocks</span>
                <span className="text-2xl font-bold text-foreground">{stocks.length}</span>
              </div>
              <div className="flex items-center justify-between p-3 bg-secondary/10 rounded-lg border border-secondary/30">
                <span className="text-sm font-medium text-muted-foreground">BUY Signals</span>
                <span className="text-2xl font-bold text-secondary">
                  {stocks.filter(s => s.signal === 'BUY').length}
                </span>
              </div>
              <div className="flex items-center justify-between p-3 bg-destructive/10 rounded-lg border border-destructive/30">
                <span className="text-sm font-medium text-muted-foreground">SELL Signals</span>
                <span className="text-2xl font-bold text-destructive">
                  {stocks.filter(s => s.signal === 'SELL').length}
                </span>
              </div>
            </CardContent>
          </Card>
        </div>
      </div>

      {/* Individual Stock Predictions */}
      <div>
        <div className="flex items-center justify-between mb-4">
          <h2 className="text-2xl font-bold text-foreground">Individual Stock Predictions</h2>
          <Button variant="outline" size="sm" onClick={fetchData} disabled={loading}>
            <RefreshCw className={`h-4 w-4 mr-2 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </Button>
        </div>

        {loading ? (
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
            {[1, 2, 3, 4].map((i) => (
              <Card key={i} className="bg-card border-border animate-pulse">
                <CardHeader>
                  <div className="h-6 bg-muted rounded w-3/4"></div>
                </CardHeader>
                <CardContent>
                  <div className="space-y-3">
                    <div className="h-4 bg-muted rounded"></div>
                    <div className="h-4 bg-muted rounded w-1/2"></div>
                  </div>
                </CardContent>
              </Card>
            ))}
          </div>
        ) : error ? (
          <Card className="bg-destructive/10 border-destructive/50">
            <CardContent className="flex items-center gap-2 pt-6">
              <AlertCircle className="h-5 w-5 text-destructive" />
              <p className="text-destructive">{error}</p>
            </CardContent>
          </Card>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
            {stocks.map((stock) => (
              <Card
                key={stock.ticker}
                className="bg-card border-border hover:border-accent/50 transition-all duration-300 hover:shadow-lg"
              >
                <CardHeader className="pb-3">
                  <CardTitle className="text-lg text-foreground">{stock.ticker}</CardTitle>
                  <CardDescription className="text-sm text-muted-foreground">
                    {stock.company_name}
                  </CardDescription>
                </CardHeader>
                <CardContent className="space-y-4">
                  <div className="flex items-center justify-between">
                    <span className="text-muted-foreground text-sm font-medium">Signal:</span>
                    <div
                      className={`flex items-center gap-1 px-3 py-1 rounded-full font-semibold text-sm ${
                        stock.signal === 'BUY'
                          ? 'bg-secondary/20 text-secondary border border-secondary/30'
                          : 'bg-destructive/20 text-destructive border border-destructive/30'
                      }`}
                    >
                      {stock.signal === 'BUY' ? (
                        <TrendingUp className="h-4 w-4" />
                      ) : (
                        <TrendingDown className="h-4 w-4" />
                      )}
                      {stock.signal}
                    </div>
                  </div>

                  <div>
                    <div className="flex justify-between mb-1">
                      <span className="text-muted-foreground text-sm font-medium">Confidence</span>
                      <span className="text-muted-foreground text-xs">
                        {((stock.confidence || 0) * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="w-full bg-muted rounded-full h-2 overflow-hidden">
                      <div
                        className={`h-2 rounded-full transition-all ${
                          stock.signal === 'BUY' ? 'bg-secondary' : 'bg-destructive'
                        }`}
                        style={{ width: `${(stock.confidence || 0) * 100}%` }}
                      ></div>
                    </div>
                  </div>

                  <div className="border-t border-border pt-3 space-y-2">
                    <div className="flex justify-between text-sm">
                      <span className="text-muted-foreground">Current Price:</span>
                      <span className="text-foreground font-medium">
                        Rs. {stock.last_price.toFixed(2)}
                      </span>
                    </div>
                    <div className="flex justify-between text-sm">
                      <span className="text-muted-foreground">Change:</span>
                      <span
                        className={`font-medium ${
                          stock.change_pct >= 0 ? 'text-secondary' : 'text-destructive'
                        }`}
                      >
                        {stock.change_pct >= 0 ? '+' : ''}
                        {stock.change_pct.toFixed(2)}%
                      </span>
                    </div>
                  </div>
                </CardContent>
              </Card>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}