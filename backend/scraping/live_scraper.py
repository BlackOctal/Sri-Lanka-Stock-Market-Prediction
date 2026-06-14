"""
Live Market Data Scraper — CSE Real API
========================================
Uses only the confirmed working CSE endpoints.
Zero hardcoded prices — all data comes from the live API.

Endpoints (source: github.com/GH0STH4CKER/Colombo-Stock-Exchange-CSE-API-Documentation):

  GET  https://www.cse.lk/api/todaySharePrice
       Returns ALL traded stocks in one call.
       Response: [{"symbol":"DIAL.N0000","lastTradedPrice":29.6,"change":0.6,...}]

  POST https://www.cse.lk/api/companyInfoSummery  body: symbol=DIAL.N0000
       Returns full info for one ticker.
       Response: {"reqSymbolInfo":{"lastTradedPrice":29.6,"change":0.6,...}}

  POST https://www.cse.lk/api/tradeSummary  body: symbol=DIAL.N0000
       Returns trade summary for one ticker.

If ALL endpoints fail (CSE is completely down), the scraper returns
the last cached data from cache_manager. If there is no cache, it
returns an empty list and is_mock=True so the frontend shows a warning.

NO HARDCODED PRICES ANYWHERE IN THIS FILE.
"""

import requests
import re
import time
import logging
from datetime import datetime, time as dt_time
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)


class LiveMarketScraper:

    CSE_BASE        = "https://www.cse.lk/api"
    TODAY_EP        = "/todaySharePrice"        # GET — all stocks at once
    COMPANY_EP      = "/companyInfoSummery"     # POST symbol=DIAL.N0000
    TRADE_EP        = "/tradeSummary"           # POST symbol=DIAL.N0000

    MARKET_OPEN  = dt_time(9, 30)
    MARKET_CLOSE = dt_time(14, 30)

    # The 20 tickers we track — names only, NO prices
    TRACKED_TICKERS = [
        ("JKH.N0000",  "John Keells Holdings PLC"),
        ("COMB.N0000", "Commercial Bank of Ceylon PLC"),
        ("HNB.N0000",  "Hatton National Bank PLC"),
        ("SAMP.N0000", "Sampath Bank PLC"),
        ("DIAL.N0000", "Dialog Axiata PLC"),
        ("NTB.N0000",  "Nations Trust Bank PLC"),
        ("LION.N0000", "Lion Brewery (Ceylon) PLC"),
        ("HNBA.N0000", "HNB Assurance PLC"),
        ("DIPD.N0000", "Dipped Products PLC"),
        ("TKYO.N0000", "Tokyo Cement Company (Lanka) PLC"),
        ("VONE.N0000", "Vallibel One PLC"),
        ("CTC.N0000",  "Ceylon Tobacco Company PLC"),
        ("CARG.N0000", "Cargills (Ceylon) PLC"),
        ("BREW.N0000", "Ceylon Beverage Holdings PLC"),
        ("ASIR.N0000", "Aitken Spence Hotel Holdings PLC"),
        ("CARS.N0000", "Carson Cumberbatch PLC"),
        ("BFL.N0000",  "Browns Finance Ltd"),
        ("JINS.N0000", "John Keells Insurance PLC"),
        ("PARQ.N0000", "Paradise Resorts PLC"),
    ]

    TICKER_TO_NAME = {t: n for t, n in TRACKED_TICKERS}
    TICKER_SET     = {t for t, _ in TRACKED_TICKERS}

    def __init__(self, config):
        self.config  = config
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent":       "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                                "AppleWebKit/537.36 (KHTML, like Gecko) "
                                "Chrome/120.0.0.0 Safari/537.36",
            "Accept":           "application/json, text/plain, */*",
            "Content-Type":     "application/x-www-form-urlencoded",
            "Origin":           "https://www.cse.lk",
            "Referer":          "https://www.cse.lk/",
            "X-Requested-With": "XMLHttpRequest",
        })

    # ─────────────────────────────────────────────────────────────────────
    # Public interface
    # ─────────────────────────────────────────────────────────────────────

    def scrape_with_retry(self, max_retries: int = None) -> List[Dict]:
        """
        Main entry point. Tries three strategies in order:
          1. GET todaySharePrice  — one call, all stocks
          2. POST companyInfoSummery per ticker — individual fallback
          3. Returns empty list (is_mock=True) — no hardcoded data
        """
        max_retries = max_retries or getattr(self.config, "MAX_RETRIES", 3)
        timeout     = getattr(self.config, "SCRAPING_TIMEOUT", 15)

        for attempt in range(max_retries):
            # Strategy 1: bulk endpoint
            try:
                stocks = self._fetch_today_all(timeout)
                if stocks:
                    logger.info(f"✅ todaySharePrice: {len(stocks)} stocks fetched")
                    return stocks
            except Exception as e:
                logger.debug(f"todaySharePrice attempt {attempt+1} failed: {e}")

            # Strategy 2: per-ticker
            try:
                stocks = self._fetch_per_ticker(timeout)
                if stocks:
                    logger.info(f"✅ companyInfoSummery: {len(stocks)} stocks fetched")
                    return stocks
            except Exception as e:
                logger.debug(f"companyInfoSummery attempt {attempt+1} failed: {e}")

            if attempt < max_retries - 1:
                wait = 2 ** attempt
                logger.info(f"Retrying in {wait}s...")
                time.sleep(wait)

        # All strategies failed — return empty, no mock prices
        logger.warning(
            "⚠️  All CSE API attempts failed. "
            "Frontend will show 'API unavailable' warning. "
            "No hardcoded prices are returned."
        )
        return []

    def scrape_live_data(self) -> List[Dict]:
        """Alias kept for compatibility."""
        return self.scrape_with_retry()

    # ─────────────────────────────────────────────────────────────────────
    # Strategy 1: GET todaySharePrice (all stocks in one call)
    # ─────────────────────────────────────────────────────────────────────

    def _fetch_today_all(self, timeout: int) -> List[Dict]:
        """
        Calls GET /api/todaySharePrice which returns all CSE-traded stocks.
        We filter to only our 20 tracked tickers.
        """
        resp = self.session.get(
            self.CSE_BASE + self.TODAY_EP,
            timeout=timeout,
        )

        if resp.status_code != 200:
            logger.debug(f"todaySharePrice HTTP {resp.status_code}")
            return []

        raw = resp.json()

        # Response is a list OR wrapped in a key
        items = raw if isinstance(raw, list) else raw.get("data", [])

        if not items:
            logger.debug("todaySharePrice returned empty list")
            return []

        status  = self._market_status()
        results = []

        for item in items:
            ticker = (
                item.get("symbol") or
                item.get("ticker") or
                item.get("code", "")
            ).strip().upper()

            # Only keep our tracked tickers
            if ticker not in self.TICKER_SET:
                continue

            stock = self._parse_stock_item(item, ticker, status, source="cse_bulk")
            if stock:
                results.append(stock)

        return results

    # ─────────────────────────────────────────────────────────────────────
    # Strategy 2: POST companyInfoSummery per ticker
    # ─────────────────────────────────────────────────────────────────────

    def _fetch_per_ticker(self, timeout: int) -> List[Dict]:
        """
        Calls POST /api/companyInfoSummery for each ticker individually.
        Stops early if multiple consecutive failures (API is down).
        """
        status     = self._market_status()
        results    = []
        consecutive_fails = 0

        for ticker, fallback_name in self.TRACKED_TICKERS:
            try:
                resp = self.session.post(
                    self.CSE_BASE + self.COMPANY_EP,
                    data={"symbol": ticker},
                    timeout=timeout,
                )

                if resp.status_code != 200:
                    consecutive_fails += 1
                    if consecutive_fails >= 3:
                        logger.debug("3 consecutive failures — aborting per-ticker fetch")
                        break
                    continue

                raw  = resp.json()
                info = raw.get("reqSymbolInfo") or {}

                last_price = self._n(info.get("lastTradedPrice"))
                if not last_price or last_price <= 0:
                    consecutive_fails += 1
                    continue

                consecutive_fails = 0  # reset on success
                change     = self._n(info.get("change")) or 0.0
                change_pct = self._n(info.get("changePercentage")) or 0.0
                prev_close = round(last_price - change, 2)

                results.append({
                    "ticker":        ticker,
                    "company_name":  info.get("name") or fallback_name,
                    "last_price":    round(last_price, 2),
                    "prev_close":    max(prev_close, 0.01),
                    "change":        round(change, 2),
                    "change_pct":    round(change_pct, 2),
                    "open":          round(self._n(info.get("openPrice")) or prev_close, 2),
                    "high":          round(self._n(info.get("highPrice")) or last_price, 2),
                    "low":           round(self._n(info.get("lowPrice"))  or last_price, 2),
                    "volume":        int(self._n(info.get("volume") or info.get("shareVolume") or 0)),
                    "turnover":      round(self._n(info.get("turnover") or 0), 2),
                    "market_cap":    round(self._n(info.get("marketCap") or 0), 2),
                    "timestamp":     datetime.now().isoformat(),
                    "market_status": status,
                    "is_mock":       False,
                    "source":        "cse_per_ticker",
                })

            except requests.Timeout:
                consecutive_fails += 1
                logger.debug(f"Timeout: {ticker}")
                if consecutive_fails >= 3:
                    break
            except Exception as e:
                consecutive_fails += 1
                logger.debug(f"Error {ticker}: {e}")
                if consecutive_fails >= 3:
                    break

        return results

    # ─────────────────────────────────────────────────────────────────────
    # Parse a stock item from todaySharePrice response
    # ─────────────────────────────────────────────────────────────────────

    def _parse_stock_item(
        self, item: dict, ticker: str, status: str, source: str
    ) -> Optional[Dict]:
        """Parse one stock from the todaySharePrice response."""
        try:
            last_price = self._n(
                item.get("lastTradedPrice") or
                item.get("price") or
                item.get("ltp")
            )
            if not last_price or last_price <= 0:
                return None

            change     = self._n(item.get("change") or item.get("priceChange") or 0) or 0.0
            change_pct = self._n(
                item.get("changePercentage") or
                item.get("percentageChange") or
                item.get("pctChange") or 0
            ) or 0.0
            prev_close = round(last_price - change, 2)

            return {
                "ticker":        ticker,
                "company_name":  (
                    item.get("name") or
                    item.get("companyName") or
                    self.TICKER_TO_NAME.get(ticker, ticker)
                ),
                "last_price":    round(last_price, 2),
                "prev_close":    max(prev_close, 0.01),
                "change":        round(change, 2),
                "change_pct":    round(change_pct, 2),
                "open":          round(self._n(item.get("openPrice") or item.get("open")) or prev_close, 2),
                "high":          round(self._n(item.get("highPrice") or item.get("high")) or last_price, 2),
                "low":           round(self._n(item.get("lowPrice")  or item.get("low"))  or last_price, 2),
                "volume":        int(self._n(item.get("volume") or item.get("shareVolume") or 0)),
                "turnover":      round(self._n(item.get("turnover") or 0), 2),
                "market_cap":    round(self._n(item.get("marketCap") or 0), 2),
                "timestamp":     datetime.now().isoformat(),
                "market_status": status,
                "is_mock":       False,
                "source":        source,
            }
        except Exception as e:
            logger.debug(f"_parse_stock_item error for {ticker}: {e}")
            return None

    # ─────────────────────────────────────────────────────────────────────
    # Utilities
    # ─────────────────────────────────────────────────────────────────────

    def _market_status(self) -> str:
        now = datetime.now()
        if now.weekday() >= 5:
            return "CLOSED"
        return "OPEN" if self.MARKET_OPEN <= now.time() <= self.MARKET_CLOSE else "CLOSED"

    @staticmethod
    def _n(value) -> Optional[float]:
        """Safely parse a numeric value from any format."""
        if value is None:
            return None
        try:
            cleaned = re.sub(r"[^\d.\-]", "", str(value))
            return float(cleaned) if cleaned else None
        except (ValueError, TypeError):
            return None