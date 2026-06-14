"""
CSE Live Data Fetcher — Multi-Strategy
=======================================
Fetches real live stock data from the Colombo Stock Exchange.

The CSE website is an Angular SPA so BeautifulSoup cannot scrape it.
Instead this fetcher calls the internal JSON API endpoints the Angular
app itself uses in the background.

Strategy order (tries each until one works):
  1. GET  /api/todaySharePrice          → all stocks in one call (fastest)
  2. POST /api/companyInfoSummery.do    → per-ticker quote
  3. POST /api/tradeSummary             → per-ticker trade summary fallback

If ALL strategies fail (CSE completely down / blocking):
  - Returns empty list with is_mock=True
  - Caller shows a warning, but NO fake/hardcoded prices are returned

Key headers sent to avoid bot-detection:
  User-Agent, Accept, Content-Type, Origin, Referer, X-Requested-With
"""

import requests
import re
import time
import logging
from datetime import datetime, date, time as dt_time
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)


class CSELiveFetcher:
    """
    Fetches live CSE data using multiple endpoint strategies.
    Zero hardcoded prices — all data comes from the live API.
    """

    BASE_URL      = "https://www.cse.lk"
    TODAY_EP      = "/api/todaySharePrice"        # GET — all stocks at once
    SUMMARY_EP    = "/api/companyInfoSummery.do"  # POST symbol=JKH.N0000
    SUMMARY_EP2   = "/api/companyInfoSummery"     # POST without .do
    TRADE_EP      = "/api/tradeSummary"           # POST symbol=JKH.N0000
    INTRADAY_EP   = "/api/intradayChart.do"       # POST tick data
    HISTORY_EP    = "/api/chart.do"               # POST historical OHLCV

    MARKET_OPEN  = dt_time(9, 30)
    MARKET_CLOSE = dt_time(14, 30)

    HEADERS = {
        "User-Agent":       "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                            "AppleWebKit/537.36 (KHTML, like Gecko) "
                            "Chrome/120.0.0.0 Safari/537.36",
        "Accept":           "application/json, text/plain, */*",
        "Accept-Language":  "en-US,en;q=0.9",
        "Content-Type":     "application/x-www-form-urlencoded",
        "Origin":           "https://www.cse.lk",
        "Referer":          "https://www.cse.lk/pages/market-statistics/market-summary.component.html",
        "X-Requested-With": "XMLHttpRequest",
    }

    DEFAULT_TICKERS = [
        "JKH.N0000",  "COMB.N0000", "HNB.N0000",  "SAMP.N0000", "DIAL.N0000",
        "NTB.N0000",  "LION.N0000", "HNBA.N0000", "DIPD.N0000", "TKYO.N0000",
        "VONE.N0000", "CTC.N0000",  "CARG.N0000",  "ASIR.N0000",
        "CARS.N0000", "BFL.N0000",   "JINS.N0000", "PARQ.N0000",
    ]

    COMPANY_NAMES = {
        "JKH.N0000":  "John Keells Holdings PLC",
        "COMB.N0000": "Commercial Bank of Ceylon PLC",
        "HNB.N0000":  "Hatton National Bank PLC",
        "SAMP.N0000": "Sampath Bank PLC",
        "DIAL.N0000": "Dialog Axiata PLC",
        "NTB.N0000":  "Nations Trust Bank PLC",
        "LION.N0000": "Lion Brewery (Ceylon) PLC",
        "HNBA.N0000": "HNB Assurance PLC",
        "DIPD.N0000": "Dipped Products PLC",
        "TKYO.N0000": "Tokyo Cement Company (Lanka) PLC",
        "VONE.N0000": "Vallibel One PLC",
        "CTC.N0000":  "Ceylon Tobacco Company PLC",
        "CARG.N0000": "Cargills (Ceylon) PLC",
        "ASIR.N0000": "Aitken Spence Hotel Holdings PLC",
        "CARS.N0000": "Expolanka Holdings PLC",
        "BFL.N0000":  "Browns Finance Ltd",
        "JINS.N0000": "John Keells Insurance PLC",
        "PARQ.N0000": "Paradise Resorts PLC",
    }

    TICKER_SET = set(DEFAULT_TICKERS)

    def __init__(self, timeout: int = 15):
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(self.HEADERS)

    # ─────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────

    def get_all_stocks(self) -> List[Dict]:
        """
        Fetch current price snapshot for all 20 tracked tickers.

        Tries strategies in order:
          1. Bulk endpoint (GET /api/todaySharePrice) — fastest
          2. Per-ticker (POST /api/companyInfoSummery.do) — fallback
          3. Per-ticker (POST /api/tradeSummary) — second fallback

        Returns empty list (is_mock=True) if all strategies fail.
        """
        status = self._market_status()

        # Strategy 1: bulk endpoint — one call, all stocks
        try:
            stocks = self._fetch_bulk(status)
            if stocks:
                logger.info(
                    f"[CSELiveFetcher] Strategy 1 (bulk): {len(stocks)} stocks fetched"
                )
                return stocks
        except Exception as e:
            logger.debug(f"[CSELiveFetcher] Bulk endpoint failed: {e}")

        # Strategy 2: per-ticker summary
        try:
            stocks = self._fetch_per_ticker(status)
            if stocks:
                logger.info(
                    f"[CSELiveFetcher] Strategy 2 (per-ticker): {len(stocks)} stocks fetched"
                )
                return stocks
        except Exception as e:
            logger.debug(f"[CSELiveFetcher] Per-ticker endpoint failed: {e}")

        # All failed
        logger.warning(
            "[CSELiveFetcher] All CSE API strategies failed. "
            "Returning empty list — frontend will show API unavailable warning."
        )
        return []

    def get_stock_quote(self, ticker: str) -> Optional[Dict]:
        """
        Fetch current quote for a single ticker.
        Tries the ticker both with and without the .N0000 suffix.
        """
        status   = self._market_status()
        variants = [ticker, ticker.split(".")[0]]

        for sym in variants:
            # Try companyInfoSummery.do
            for ep in [self.SUMMARY_EP, self.SUMMARY_EP2]:
                try:
                    resp = self.session.post(
                        self.BASE_URL + ep,
                        data={"symbol": sym},
                        timeout=self.timeout,
                    )
                    if resp.status_code == 200:
                        parsed = self._parse_summary_response(
                            resp.json(), ticker, status
                        )
                        if parsed:
                            return parsed
                except Exception as e:
                    logger.debug(f"[CSELiveFetcher] Quote {ep} {ticker}: {e}")

            # Try tradeSummary
            try:
                resp = self.session.post(
                    self.BASE_URL + self.TRADE_EP,
                    data={"symbol": sym},
                    timeout=self.timeout,
                )
                if resp.status_code == 200:
                    parsed = self._parse_trade_response(
                        resp.json(), ticker, status
                    )
                    if parsed:
                        return parsed
            except Exception as e:
                logger.debug(f"[CSELiveFetcher] tradeSummary {ticker}: {e}")

        return None

    def get_intraday(self, ticker: str, trade_date: str = None) -> List[Dict]:
        """
        Fetch intraday tick data for one stock on a given date.
        trade_date: 'YYYY-MM-DD', defaults to today.
        """
        if not trade_date:
            trade_date = date.today().strftime("%Y-%m-%d")

        for ep, body in [
            (self.INTRADAY_EP, {"symbol": ticker, "date": trade_date}),
            ("/api/trade.do",  {"symbol": ticker.split(".")[0], "date": trade_date}),
        ]:
            try:
                resp = self.session.post(
                    self.BASE_URL + ep, data=body, timeout=self.timeout
                )
                if resp.status_code == 200:
                    ticks = self._parse_intraday(resp.json())
                    if ticks:
                        return ticks
            except Exception as e:
                logger.debug(f"[CSELiveFetcher] Intraday {ep} {ticker}: {e}")

        return []

    def get_historical(self, ticker: str, from_date: str, to_date: str) -> List[Dict]:
        """Fetch historical OHLCV bars for a date range."""
        try:
            resp = self.session.post(
                self.BASE_URL + self.HISTORY_EP,
                data={"symbol": ticker, "startDate": from_date, "endDate": to_date},
                timeout=self.timeout,
            )
            if resp.status_code == 200:
                return self._parse_historical(resp.json())
        except Exception as e:
            logger.debug(f"[CSELiveFetcher] Historical {ticker}: {e}")
        return []

    # ─────────────────────────────────────────────────────────────────────
    # Private fetch strategies
    # ─────────────────────────────────────────────────────────────────────

    def _fetch_bulk(self, status: str) -> List[Dict]:
        """
        Strategy 1 — GET /api/todaySharePrice
        Returns all traded stocks in one call.
        """
        resp = self.session.get(
            self.BASE_URL + self.TODAY_EP,
            timeout=self.timeout,
        )
        if resp.status_code != 200:
            logger.debug(f"[CSELiveFetcher] todaySharePrice HTTP {resp.status_code}")
            return []

        raw   = resp.json()
        items = raw if isinstance(raw, list) else raw.get("data", [])

        if not items:
            return []

        results = []
        for item in items:
            ticker = (
                item.get("symbol") or
                item.get("ticker") or
                item.get("code", "")
            ).strip().upper()

            if ticker not in self.TICKER_SET:
                continue

            stock = self._build_stock_dict(item, ticker, status, "cse_bulk")
            if stock:
                results.append(stock)

        return results

    def _fetch_per_ticker(self, status: str) -> List[Dict]:
        """
        Strategy 2 — POST /api/companyInfoSummery.do per ticker.
        Stops early after 3 consecutive failures (API is down).
        """
        results           = []
        consecutive_fails = 0

        for ticker in self.DEFAULT_TICKERS:
            if consecutive_fails >= 3:
                logger.debug("[CSELiveFetcher] 3 consecutive failures — stopping")
                break

            try:
                # Try both endpoint variants
                parsed = None
                for ep in [self.SUMMARY_EP, self.SUMMARY_EP2]:
                    resp = self.session.post(
                        self.BASE_URL + ep,
                        data={"symbol": ticker},
                        timeout=self.timeout,
                    )
                    if resp.status_code == 200:
                        parsed = self._parse_summary_response(
                            resp.json(), ticker, status
                        )
                        if parsed:
                            break

                if parsed:
                    results.append(parsed)
                    consecutive_fails = 0
                else:
                    consecutive_fails += 1

            except requests.Timeout:
                consecutive_fails += 1
                logger.debug(f"[CSELiveFetcher] Timeout: {ticker}")
            except Exception as e:
                consecutive_fails += 1
                logger.debug(f"[CSELiveFetcher] Error {ticker}: {e}")

        return results

    # ─────────────────────────────────────────────────────────────────────
    # Parsers
    # ─────────────────────────────────────────────────────────────────────

    def _parse_summary_response(
        self, raw: dict, ticker: str, status: str
    ) -> Optional[Dict]:
        """Parse companyInfoSummery response (handles multiple wrapper keys)."""
        try:
            # Unwrap possible nested keys
            data = (
                raw.get("reqSymbolInfo") or
                raw.get("reqData") or
                raw.get("data") or
                raw.get("companyData") or
                raw.get("summary") or
                raw
            )
            if isinstance(data, list):
                data = data[0] if data else {}
            if not data or not isinstance(data, dict):
                return None

            last_price = self._n(
                data.get("lastTradedPrice") or data.get("last_price") or
                data.get("closingPrice")    or data.get("close")     or
                data.get("ltp")
            )
            if not last_price or last_price <= 0:
                return None

            change     = self._n(data.get("change") or data.get("priceChange") or 0) or 0.0
            change_pct = self._n(
                data.get("changePercentage") or data.get("percentageChange") or
                data.get("change_pct") or 0
            ) or 0.0
            prev_close = self._n(
                data.get("previousClose") or data.get("prev_close") or
                data.get("prevClose")
            ) or round(last_price - change, 2)

            return self._build_stock_dict(
                {
                    "lastTradedPrice":    last_price,
                    "change":             change,
                    "changePercentage":   change_pct,
                    "previousClose":      prev_close,
                    "openPrice":          data.get("openPrice") or data.get("open"),
                    "highPrice":          data.get("highPrice") or data.get("high"),
                    "lowPrice":           data.get("lowPrice")  or data.get("low"),
                    "volume":             data.get("volume") or data.get("shareVolume") or 0,
                    "turnover":           data.get("turnover") or 0,
                    "marketCap":          data.get("marketCap") or 0,
                    "name":               data.get("companyName") or data.get("name"),
                },
                ticker, status, "cse_summary"
            )
        except Exception as e:
            logger.debug(f"[CSELiveFetcher] _parse_summary_response {ticker}: {e}")
            return None

    def _parse_trade_response(
        self, raw: dict, ticker: str, status: str
    ) -> Optional[Dict]:
        """Parse tradeSummary response."""
        try:
            data = raw.get("reqSymbolInfo") or raw.get("data") or raw
            if isinstance(data, list):
                data = data[0] if data else {}
            if not data or not isinstance(data, dict):
                return None

            last_price = self._n(
                data.get("lastTradedPrice") or data.get("closingPrice")
            )
            if not last_price or last_price <= 0:
                return None

            return self._build_stock_dict(data, ticker, status, "cse_trade")
        except Exception as e:
            logger.debug(f"[CSELiveFetcher] _parse_trade_response {ticker}: {e}")
            return None

    def _build_stock_dict(
        self, item: dict, ticker: str, status: str, source: str
    ) -> Optional[Dict]:
        """Build standardised stock dict from any raw item dict."""
        try:
            last_price = self._n(
                item.get("lastTradedPrice") or item.get("last_price") or
                item.get("closingPrice")    or item.get("close")     or
                item.get("price")           or item.get("ltp")
            )
            if not last_price or last_price <= 0:
                return None

            change     = self._n(
                item.get("change") or item.get("priceChange") or 0
            ) or 0.0
            change_pct = self._n(
                item.get("changePercentage") or item.get("percentageChange") or
                item.get("pctChange") or 0
            ) or 0.0
            prev_close = self._n(
                item.get("previousClose") or item.get("prevClose") or
                item.get("prev_close")
            ) or round(last_price - change, 2)

            return {
                "ticker":        ticker,
                "company_name":  (
                    item.get("companyName") or item.get("company_name") or
                    item.get("name") or self.COMPANY_NAMES.get(ticker, ticker)
                ),
                "last_price":    round(last_price, 2),
                "prev_close":    round(max(prev_close, 0.01), 2),
                "change":        round(change, 2),
                "change_pct":    round(change_pct, 2),
                "open":   round(self._n(item.get("openPrice")  or item.get("open"))  or prev_close, 2),
                "high":   round(self._n(item.get("highPrice")  or item.get("high"))  or last_price, 2),
                "low":    round(self._n(item.get("lowPrice")   or item.get("low"))   or last_price, 2),
                "volume":        int(self._n(item.get("volume") or item.get("shareVolume") or 0)),
                "turnover":      round(self._n(item.get("turnover") or 0), 2),
                "market_cap":    round(self._n(item.get("marketCap") or 0), 2),
                "timestamp":     datetime.now().isoformat(),
                "market_status": status,
                "is_mock":       False,
                "source":        source,
            }
        except Exception as e:
            logger.debug(f"[CSELiveFetcher] _build_stock_dict {ticker}: {e}")
            return None

    def _parse_intraday(self, raw) -> List[Dict]:
        """Parse tick data from intraday/trade endpoints."""
        ticks = []
        try:
            items = (
                raw.get("data") or raw.get("tradeData") or
                raw.get("trades") or raw.get("reqData") or
                (raw if isinstance(raw, list) else [])
            )
            for item in items:
                price = self._n(
                    item.get("price") or item.get("tradePrice") or item.get("last")
                )
                if not price:
                    continue
                ticks.append({
                    "time":   item.get("time") or item.get("tradeTime") or "",
                    "price":  round(float(price), 2),
                    "volume": int(self._n(item.get("volume") or item.get("quantity") or 0)),
                    "type":   item.get("type") or "TRADE",
                })
        except Exception as e:
            logger.debug(f"[CSELiveFetcher] _parse_intraday: {e}")
        return ticks

    def _parse_historical(self, raw) -> List[Dict]:
        """Parse historical OHLCV bars."""
        bars = []
        try:
            items = (
                raw.get("data") or raw.get("chartData") or
                (raw if isinstance(raw, list) else [])
            )
            for item in items:
                bars.append({
                    "date":   item.get("date") or item.get("tradeDate", ""),
                    "open":   self._n(item.get("open")  or item.get("openPrice"))  or 0,
                    "high":   self._n(item.get("high")  or item.get("highPrice"))  or 0,
                    "low":    self._n(item.get("low")   or item.get("lowPrice"))   or 0,
                    "close":  self._n(item.get("close") or item.get("closingPrice")) or 0,
                    "volume": int(self._n(item.get("volume") or 0)),
                })
        except Exception as e:
            logger.debug(f"[CSELiveFetcher] _parse_historical: {e}")
        return bars

    # ─────────────────────────────────────────────────────────────────────
    # Helpers
    # ─────────────────────────────────────────────────────────────────────

    def _market_status(self) -> str:
        """CSE trading hours: weekdays 09:30–14:30 Sri Lanka time."""
        now = datetime.now()
        if now.weekday() >= 5:
            return "CLOSED"
        return "OPEN" if self.MARKET_OPEN <= now.time() <= self.MARKET_CLOSE else "CLOSED"

    @staticmethod
    def _n(val) -> Optional[float]:
        """Safely parse numeric value from any format."""
        if val is None:
            return None
        try:
            cleaned = re.sub(r"[^\d.\-]", "", str(val))
            return float(cleaned) if cleaned else None
        except (ValueError, TypeError):
            return None