"""
crypto_portfolio_service.py
Unified crypto portfolio: fetch balances from Binance + Coinbase + Kraken,
optimize with PyPortfolioOpt, rebalance on the best-fee exchange.

Supported assets (traded on all three exchanges):
  BTC, ETH, SOL, ADA, XRP, DOGE, LINK, MATIC, AVAX, DOT, LTC, UNI

Execution venue priority: Binance > Kraken > Coinbase (fee order)
  Binance:  0.10% taker
  Kraken:   0.26% taker
  Coinbase: 0.60% taker
"""

import os
import logging
import time
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Dict, List, Optional, Tuple

import ccxt
import numpy as np
import pandas as pd
import yfinance as yf
from pypfopt import EfficientFrontier, risk_models, expected_returns

logger = logging.getLogger(__name__)

# ── Supported universe ───────────────────────────────────────────────────────
CRYPTO_UNIVERSE = {
    "BTC":   "BTC-USD",
    "ETH":   "ETH-USD",
    "SOL":   "SOL-USD",
    "ADA":   "ADA-USD",
    "XRP":   "XRP-USD",
    "DOGE":  "DOGE-USD",
    "LINK":  "LINK-USD",
    "AVAX":  "AVAX-USD",
    "DOT":   "DOT-USD",
    "LTC":   "LTC-USD",
    "UNI":   "UNI-USD",
    "MATIC": "MATIC-USD",
}

# Stablecoins / fiat — count as cash, not investable assets
STABLES = {"USDT", "USDC", "BUSD", "DAI", "TUSD", "USDP", "USD", "EUR", "GBP"}

# Minimum balance value (USD) to count a holding as a real position
MIN_POSITION_USD = 1.0

# Price cache to avoid hammering yfinance (5-min TTL)
_price_cache: Dict[str, Tuple[float, float]] = {}  # symbol -> (price, timestamp)
_PRICE_TTL = 300


class CryptoPortfolioService:

    def __init__(self):
        self._binance  = None
        self._coinbase = None
        self._kraken   = None
        self._init_exchanges()

    # ── Exchange init ────────────────────────────────────────────────────────

    def _init_exchanges(self):
        """
        Initialize exchange clients without calling load_markets() (too slow/flaky at startup).
        Each exchange is validated by a lightweight fetch_balance() probe instead.
        IPv4 is forced for Binance US which doesn't support IPv6.
        """
        import socket as _socket

        # ── IPv4 force for Binance (IPv6 returns -71012) ─────────────────────
        _orig_getaddrinfo = _socket.getaddrinfo
        def _ipv4_only(host, port, family=0, type=0, proto=0, flags=0):
            return _orig_getaddrinfo(host, port, _socket.AF_INET, type, proto, flags)

        # Binance US
        bk = os.getenv("BINANCE_API_KEY", "").strip()
        bs = os.getenv("BINANCE_SECRET_KEY", "").strip()
        if bk and bs and not bk.startswith("your_"):
            try:
                ex = ccxt.binanceus({
                    "apiKey": bk, "secret": bs,
                    "enableRateLimit": True,
                    "options": {"defaultType": "spot"},
                })
                _socket.getaddrinfo = _ipv4_only
                ex.fetch_balance()          # probe — raises if creds invalid
                _socket.getaddrinfo = _orig_getaddrinfo
                self._binance = ex
                logger.info("[CryptoPF] Binance US connected")
            except Exception as e:
                _socket.getaddrinfo = _orig_getaddrinfo
                logger.warning("[CryptoPF] Binance init failed: %s", str(e)[:120])

        # Coinbase Advanced Trade — use official SDK (CDP JWT auth)
        ck = os.getenv("COINBASE_API_KEY", "").strip()
        cs = os.getenv("COINBASE_SECRET_KEY", "").strip()
        if cs:
            cs = cs.encode("raw_unicode_escape").decode("unicode_escape")
        if ck and cs and not ck.startswith("your_"):
            try:
                from coinbase.rest import RESTClient as _CB
                cb = _CB(api_key=ck, api_secret=cs)
                cb.get_accounts()           # probe
                self._coinbase = cb
                logger.info("[CryptoPF] Coinbase connected via official SDK")
            except Exception as e:
                logger.warning("[CryptoPF] Coinbase init failed: %s", str(e)[:120])

        # Kraken
        kk = os.getenv("KRAKEN_API_KEY", "").strip()
        ks = os.getenv("KRAKEN_SECRET_KEY", "").strip()
        if kk and ks and not kk.startswith("your_"):
            try:
                ex = ccxt.kraken({
                    "apiKey": kk, "secret": ks,
                    "enableRateLimit": True,
                })
                ex.fetch_balance()
                self._kraken = ex
                logger.info("[CryptoPF] Kraken connected")
            except Exception as e:
                logger.warning("[CryptoPF] Kraken init failed: %s", str(e)[:120])

        connected = [n for n, v in [("Binance", self._binance), ("Coinbase", self._coinbase), ("Kraken", self._kraken)] if v]
        if connected:
            logger.info("[CryptoPF] Ready on: %s", ", ".join(connected))
        else:
            logger.error("[CryptoPF] No exchanges connected — check API keys in .env")
        if not any([self._binance, self._coinbase, self._kraken]):
            logger.error("[CryptoPF] No exchanges connected — check API keys in .env")

    # ── Price fetch ──────────────────────────────────────────────────────────

    def get_price(self, symbol: str) -> float:
        """Cached USD price for a crypto symbol."""
        now = time.time()
        if symbol in _price_cache:
            price, ts = _price_cache[symbol]
            if now - ts < _PRICE_TTL:
                return price

        yf_sym = CRYPTO_UNIVERSE.get(symbol.upper(), f"{symbol.upper()}-USD")
        try:
            t = yf.Ticker(yf_sym)
            hist = t.history(period="1d", interval="5m")
            if not hist.empty:
                price = float(hist["Close"].iloc[-1])
                _price_cache[symbol.upper()] = (price, now)
                return price
        except Exception as e:
            logger.debug("[CryptoPF] price fetch %s: %s", symbol, e)

        # Fallback: try fetching from a connected exchange
        for ex in [self._binance, self._kraken, self._coinbase]:
            if ex is None:
                continue
            try:
                ticker = ex.fetch_ticker(f"{symbol.upper()}/USDT")
                price = float(ticker["last"])
                _price_cache[symbol.upper()] = (price, now)
                return price
            except Exception:
                continue

        return 0.0

    # ── Balance fetch ────────────────────────────────────────────────────────

    def _fetch_exchange_balances(self, exchange, name: str) -> Dict[str, float]:
        """Return {symbol: usd_value} for a single exchange."""
        if exchange is None:
            return {}

        # ── Coinbase SDK (different response format) ──────────────────────
        try:
            from coinbase.rest import RESTClient as _CB
            if isinstance(exchange, _CB):
                result = {}
                resp = exchange.get_accounts()
                for acct in resp.accounts:
                    sym = acct.currency
                    qty = float(acct.available_balance["value"])
                    if qty <= 0 or sym in STABLES:
                        continue
                    price = self.get_price(sym)
                    usd_val = qty * price
                    if usd_val >= MIN_POSITION_USD:
                        result[sym] = usd_val
                return result
        except ImportError:
            pass
        except Exception as e:
            logger.warning("[CryptoPF] Coinbase balance fetch failed: %s", e)
            return {}

        # ── ccxt exchanges (Binance / Kraken) ─────────────────────────────
        import socket as _socket
        _orig = _socket.getaddrinfo
        if name == "Binance":
            _socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _orig(h, p, _socket.AF_INET, t, pr, fl)
        try:
            bal = exchange.fetch_balance()
        except Exception as e:
            # e.g. Kraken "EAPI:Invalid nonce" when ARB uses the same API key
            # concurrently. Previously this escaped and 500'd /crypto/balances.
            logger.warning("[CryptoPF] %s balance fetch failed: %s", name, e)
            return {}
        finally:
            _socket.getaddrinfo = _orig
        try:
            result = {}
            for sym, data in bal.get("total", {}).items():
                qty = float(data) if data else 0.0
                if qty <= 0 or sym in STABLES:
                    continue
                price = self.get_price(sym)
                usd_val = qty * price
                if usd_val >= MIN_POSITION_USD:
                    result[sym] = usd_val
            return result
        except Exception as e:
            logger.warning("[CryptoPF] %s balance fetch failed: %s", name, e)
            return {}

    def _get_balances_from_arb(self) -> Optional[Dict]:
        """
        Proxy balance fetch through ArbitrageMachine's /api/balances endpoint.

        ARB is the single owner of all exchange connections (Coinbase, Binance,
        Kraken). SP connecting directly to the same exchanges with the same API
        keys causes InvalidNonce errors (parallel requests, colliding nonces).

        Returns None if ARB is unreachable — caller falls back to direct fetch.
        """
        import urllib.request as _ur
        import json as _j
        arb_url = os.getenv("ARBITRAGE_URL", "http://127.0.0.1:8000")
        api_key = os.getenv("INTERNAL_API_KEY", "")
        if not api_key:
            return None
        try:
            req = _ur.Request(
                f"{arb_url}/api/balances",
                headers={"X-API-Key": api_key},
                method="GET",
            )
            with _ur.urlopen(req, timeout=5) as r:
                data = _j.loads(r.read())

            # ARB returns: {"balances": {"coinbaseadvanced": {"BTC":0.006,...}, ...}}
            raw = data.get("balances", {})
            binance_raw  = raw.get("binanceus", {})
            coinbase_raw = raw.get("coinbaseadvanced", raw.get("coinbase", {}))
            kraken_raw   = raw.get("kraken", {})

            # Convert qty→USD using our price cache
            def _to_usd(ex_bal: dict) -> dict:
                result = {}
                for sym, qty in ex_bal.items():
                    qty = float(qty or 0)
                    if qty <= 0 or sym in STABLES:
                        continue
                    price = self.get_price(sym)
                    usd = qty * price
                    if usd >= MIN_POSITION_USD:
                        result[sym] = usd
                return result

            binance_bal  = _to_usd(binance_raw)
            coinbase_bal = _to_usd(coinbase_raw)
            kraken_bal   = _to_usd(kraken_raw)

            # Cash (stablecoins) across all exchanges
            cash_usd = 0.0
            for ex_raw in [binance_raw, coinbase_raw, kraken_raw]:
                for sym in STABLES:
                    cash_usd += float(ex_raw.get(sym, 0) or 0)
            # Kraken USD balance
            cash_usd += float(kraken_raw.get("USD", 0) or 0)
            cash_usd += float(coinbase_raw.get("USD", 0) or 0)

            aggregated: Dict[str, float] = {}
            for bal in [binance_bal, coinbase_bal, kraken_bal]:
                for sym, usd in bal.items():
                    aggregated[sym] = aggregated.get(sym, 0.0) + usd

            total_crypto = sum(aggregated.values())
            total_value  = total_crypto + cash_usd

            logger.debug("[CryptoPF] Balances sourced from ArbitrageMachine (avoids nonce conflict)")
            return {
                "exchanges": {
                    "binance":  binance_bal,
                    "coinbase": coinbase_bal,
                    "kraken":   kraken_bal,
                },
                "holdings":      aggregated,
                "cash_usd":      round(cash_usd, 2),
                "crypto_value":  round(total_crypto, 2),
                "total_value":   round(total_value, 2),
                "connected":     {
                    "binance":  bool(binance_raw),
                    "coinbase": bool(coinbase_raw),
                    "kraken":   bool(kraken_raw),
                },
                "source": "arbitragemachine",
            }
        except Exception as e:
            logger.debug("[CryptoPF] ARB balance proxy failed (%s) — falling back to direct", e)
            return None

    def get_all_balances(self) -> Dict:
        """
        Fetch balances from all connected exchanges.

        PRIMARY: Proxies through ArbitrageMachine /api/balances (single API key owner).
        This prevents Kraken/Binance InvalidNonce errors caused by parallel requests
        from SP and ARB using the same key simultaneously.

        FALLBACK: Direct ccxt/Coinbase SDK calls (used only if ARB is unreachable).
        """
        # ── Try ARB proxy first ───────────────────────────────────────────────
        arb_result = self._get_balances_from_arb()
        if arb_result is not None:
            return arb_result

        # ── Fallback: direct exchange connections ─────────────────────────────
        logger.warning("[CryptoPF] ARB unavailable — falling back to direct exchange connections "
                       "(risk: Kraken nonce conflicts if ARB is also running)")
        binance_bal  = self._fetch_exchange_balances(self._binance,  "Binance")
        coinbase_bal = self._fetch_exchange_balances(self._coinbase, "Coinbase")
        kraken_bal   = self._fetch_exchange_balances(self._kraken,   "Kraken")

        # Stablecoin / cash balances (for total portfolio value)
        cash_usd = 0.0
        for ex, name in [(self._binance, "Binance"), (self._coinbase, "Coinbase"), (self._kraken, "Kraken")]:
            if ex is None:
                continue
            try:
                from coinbase.rest import RESTClient as _CB
                if isinstance(ex, _CB):
                    resp = ex.get_accounts()
                    for acct in resp.accounts:
                        if acct.currency in STABLES:
                            cash_usd += float(acct.available_balance["value"])
                else:
                    import socket as _s
                    _o = _s.getaddrinfo
                    if name == "Binance":
                        _s.getaddrinfo = lambda h,p,f=0,t=0,pr=0,fl=0: _o(h,p,_s.AF_INET,t,pr,fl)
                    try:
                        bal = ex.fetch_balance()
                    finally:
                        _s.getaddrinfo = _o
                    for sym in STABLES:
                        qty = float(bal.get("total", {}).get(sym, 0) or 0)
                        cash_usd += qty
            except Exception:
                pass

        # Aggregate across exchanges
        aggregated: Dict[str, float] = {}
        for bal in [binance_bal, coinbase_bal, kraken_bal]:
            for sym, usd in bal.items():
                aggregated[sym] = aggregated.get(sym, 0.0) + usd

        total_crypto = sum(aggregated.values())
        total_value  = total_crypto + cash_usd

        return {
            "exchanges": {
                "binance":  binance_bal,
                "coinbase": coinbase_bal,
                "kraken":   kraken_bal,
            },
            "holdings":      aggregated,
            "cash_usd":      round(cash_usd, 2),
            "crypto_value":  round(total_crypto, 2),
            "total_value":   round(total_value, 2),
            "connected":     {
                "binance":  self._binance  is not None,
                "coinbase": self._coinbase is not None,
                "kraken":   self._kraken   is not None,
            },
            "source": "direct",
        }

    # ── Portfolio optimization ───────────────────────────────────────────────

    def optimize(
        self,
        symbols: List[str],
        risk_tolerance: str = "medium",
        lookback_days: int = 365,
    ) -> Dict:
        """
        Run Markowitz optimization on a list of crypto symbols.
        Returns optimal weights + expected performance.
        """
        yf_symbols = []
        valid = []
        for sym in symbols:
            sym = sym.upper()
            if sym in CRYPTO_UNIVERSE:
                yf_symbols.append(CRYPTO_UNIVERSE[sym])
                valid.append(sym)
            else:
                yf_symbols.append(f"{sym}-USD")
                valid.append(sym)

        if len(valid) < 2:
            return {"error": "Need at least 2 symbols to optimize"}

        start = (datetime.now() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
        end   = datetime.now().strftime("%Y-%m-%d")

        try:
            raw = yf.download(yf_symbols, start=start, end=end, auto_adjust=True, progress=False)
            if raw.empty:
                return {"error": "No price data returned from yfinance"}

            prices = raw["Close"] if "Close" in raw.columns else raw
            if isinstance(prices, pd.Series):
                prices = prices.to_frame(name=yf_symbols[0])

            # Rename columns back to short symbols
            rename = {yf: sym for yf, sym in zip(yf_symbols, valid)}
            prices.rename(columns=rename, inplace=True)
            prices.dropna(axis=1, how="all", inplace=True)

            if prices.shape[1] < 2:
                return {"error": "Insufficient price data for optimization"}

            mu  = expected_returns.mean_historical_return(prices, frequency=365)
            cov = risk_models.sample_cov(prices, frequency=365)

            # Weight cap per asset
            max_weight = {"low": 0.30, "medium": 0.45, "high": 0.60}.get(risk_tolerance, 0.45)

            def _make_ef():
                e = EfficientFrontier(mu, cov)
                e.add_constraint(lambda w: w <= max_weight)
                return e

            # Try max_sharpe with 0% risk-free rate (appropriate for crypto)
            # Fall back to min_volatility if optimization fails
            try:
                ef = _make_ef()
                ef.max_sharpe(risk_free_rate=0.0)
                weights = ef.clean_weights()
                perf    = ef.portfolio_performance(risk_free_rate=0.0, verbose=False)
                method  = "max_sharpe"
            except Exception:
                ef = _make_ef()
                ef.min_volatility()
                weights = ef.clean_weights()
                perf    = ef.portfolio_performance(risk_free_rate=0.0, verbose=False)
                method  = "min_volatility"

            allocations = {k: round(float(v), 6) for k, v in weights.items() if v > 0.001}

            return {
                "symbols":       list(allocations.keys()),
                "allocations":   allocations,
                "performance": {
                    "expected_annual_return": round(perf[0], 4),
                    "annual_volatility":      round(perf[1], 4),
                    "sharpe_ratio":           round(perf[2], 4),
                },
                "method":         method,
                "lookback_days":  lookback_days,
                "risk_tolerance": risk_tolerance,
            }

        except Exception as e:
            logger.error("[CryptoPF] optimization failed: %s", e)
            return {"error": str(e)}

    # ── Coinbase execution helper ─────────────────────────────────────────────

    def _coinbase_execute_order(self, sym: str, side: str, usd_amount: float, price_est: float) -> dict:
        """Execute a market order on Coinbase via the official SDK."""
        import uuid
        product_id = f"{sym}-USDC"
        client_order_id = str(uuid.uuid4())

        if side == "buy":
            resp = self._coinbase.create_order(
                client_order_id=client_order_id,
                product_id=product_id,
                side="BUY",
                order_configuration={"market_market_ioc": {"quote_size": str(round(usd_amount, 2))}},
            )
        else:
            qty = round(usd_amount / price_est, 8) if price_est > 0 else 0
            resp = self._coinbase.create_order(
                client_order_id=client_order_id,
                product_id=product_id,
                side="SELL",
                order_configuration={"market_market_ioc": {"base_size": str(qty)}},
            )

        order = getattr(resp, "order", resp)
        success = getattr(order, "success", True)
        if not success:
            err = getattr(order, "error_response", "unknown error")
            raise Exception(f"Coinbase order failed: {err}")

        return {
            "id": getattr(order, "order_id", client_order_id),
            "filled": round(usd_amount / price_est, 8) if price_est > 0 else 0,
            "average": price_est,
        }

    # ── Rebalance ────────────────────────────────────────────────────────────

    def rebalance(
        self,
        allocations: Dict[str, float],
        total_value_usd: float,
        threshold: float = 0.05,
        dry_run: bool = True,
    ) -> Dict:
        """
        Rebalance crypto holdings to target allocations.
        Sells on Binance/Kraken (ccxt). Buys on Coinbase if USDC is available there,
        otherwise on primary ccxt exchange.

        Args:
            allocations: {symbol: weight} — must sum to ~1.0
            total_value_usd: total portfolio value to allocate
            threshold: skip rebalance leg if deviation < this fraction
            dry_run: if True, return planned trades without executing
        """
        # Choose primary ccxt execution venue (for sells and USDT-funded buys)
        ccxt_exchange = self._binance or self._kraken
        has_ccxt = ccxt_exchange is not None
        has_coinbase = self._coinbase is not None

        if not has_ccxt and not has_coinbase:
            return {"error": "No exchange connected for execution"}

        ccxt_name = (
            "binance" if ccxt_exchange is self._binance else
            "kraken"  if ccxt_exchange is self._kraken else
            None
        )

        # Check Coinbase USDC available for buys
        coinbase_usdc = 0.0
        if has_coinbase:
            try:
                resp = self._coinbase.get_accounts()
                for acct in resp.accounts:
                    if acct.currency in ("USDC", "USD"):
                        coinbase_usdc += float(acct.available_balance["value"])
            except Exception as e:
                logger.warning("[CryptoPF] Coinbase USDC check failed: %s", e)

        # Fetch aggregated holdings across all exchanges
        current_usd: Dict[str, float] = {}
        for ex, name in [(self._binance, "Binance"), (self._kraken, "Kraken"), (self._coinbase, "Coinbase")]:
            holdings = self._fetch_exchange_balances(ex, name)
            for sym, val in holdings.items():
                current_usd[sym] = current_usd.get(sym, 0.0) + val

        # Calculate target USD per symbol
        weight_sum = sum(allocations.values())
        if abs(weight_sum - 1.0) > 0.01:
            allocations = {k: v / weight_sum for k, v in allocations.items()}

        target_usd = {sym: total_value_usd * w for sym, w in allocations.items()}

        # Build trade list — tag each buy with its execution venue
        sells = []
        buys  = []

        all_syms = set(list(current_usd.keys()) + list(target_usd.keys()))
        for sym in all_syms:
            current = current_usd.get(sym, 0.0)
            target  = target_usd.get(sym, 0.0)
            diff    = target - current

            if target > 0 and abs(diff) < threshold * target:
                continue

            if diff == 0:
                continue

            price = self.get_price(sym)
            if price <= 0:
                logger.warning("[CryptoPF] no price for %s, skipping", sym)
                continue

            qty  = abs(diff) / price
            side = "buy" if diff > 0 else "sell"

            # Route buy to Coinbase if USDC available there, else ccxt exchange
            if side == "buy" and coinbase_usdc >= abs(diff) * 0.9:
                trade_exchange = "coinbase"
                pair = f"{sym}-USDC"  # Coinbase product_id format
            elif has_ccxt:
                trade_exchange = ccxt_name
                pair = f"{sym}/USDT"
            else:
                trade_exchange = "coinbase"
                pair = f"{sym}-USDC"

            trade = {
                "symbol":      sym,
                "pair":        pair,
                "side":        side,
                "usd_amount":  round(abs(diff), 2),
                "quantity":    round(qty, 8),
                "price_est":   round(price, 4),
                "current_usd": round(current, 2),
                "target_usd":  round(target, 2),
                "exchange":    trade_exchange,
                "status":      "planned",
            }

            if side == "sell":
                sells.append(trade)
            else:
                buys.append(trade)

        all_trades = sells + buys  # sells first

        primary_ex = ccxt_name or "coinbase"
        if dry_run:
            return {
                "dry_run":      True,
                "exchange":     primary_ex,
                "coinbase_usdc": round(coinbase_usdc, 2),
                "total_value":  total_value_usd,
                "trades":       all_trades,
                "trades_count": len(all_trades),
                "note": "Set dry_run=false to execute",
            }

        # Execute trades — route each trade to its assigned exchange
        import socket as _socket
        _orig_addr = _socket.getaddrinfo

        executed = []
        failed   = []

        for trade in all_trades:
            sym        = trade["symbol"]
            pair       = trade["pair"]
            side       = trade["side"]
            qty        = trade["quantity"]
            usd_amount = trade["usd_amount"]
            price_est  = trade["price_est"]
            trade_ex   = trade["exchange"]

            try:
                # ── Coinbase SDK path ──────────────────────────────────────
                if trade_ex == "coinbase":
                    if self._coinbase is None:
                        trade["status"] = "skipped_no_coinbase"
                        failed.append(trade)
                        continue
                    order = self._coinbase_execute_order(sym, side, usd_amount, price_est)
                    trade["status"]     = "filled"
                    trade["order_id"]   = str(order["id"])
                    trade["filled_qty"] = float(order.get("filled") or qty)
                    trade["avg_price"]  = float(order.get("average") or price_est)
                    executed.append(trade)
                    logger.info("[CryptoPF] coinbase %s %s usd=%.2f id=%s", side, sym, usd_amount, trade["order_id"])

                # ── ccxt path (Binance / Kraken) ───────────────────────────
                else:
                    ex = ccxt_exchange
                    # Load markets lazily if not loaded yet
                    if not getattr(ex, "markets", None):
                        if trade_ex == "binance":
                            _socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _orig_addr(h, p, _socket.AF_INET, t, pr, fl)
                        try:
                            ex.load_markets()
                        finally:
                            _socket.getaddrinfo = _orig_addr

                    if pair not in ex.markets:
                        trade["status"] = "skipped_no_pair"
                        failed.append(trade)
                        continue

                    market   = ex.markets[pair]
                    min_qty  = market.get("limits", {}).get("amount", {}).get("min", 0)
                    min_cost = market.get("limits", {}).get("cost",   {}).get("min", 0)
                    if qty < (min_qty or 0) or usd_amount < (min_cost or 0):
                        trade["status"] = "skipped_below_minimum"
                        failed.append(trade)
                        continue

                    if trade_ex == "binance":
                        _socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _orig_addr(h, p, _socket.AF_INET, t, pr, fl)
                    try:
                        order = ex.create_market_order(pair, side, qty)
                    finally:
                        _socket.getaddrinfo = _orig_addr

                    trade["status"]     = "filled"
                    trade["order_id"]   = str(order.get("id", ""))
                    trade["filled_qty"] = float(order.get("filled", qty))
                    trade["avg_price"]  = float(order.get("average", price_est) or price_est)
                    executed.append(trade)
                    logger.info("[CryptoPF] %s %s %s qty=%.6f id=%s", trade_ex, side, sym, qty, trade["order_id"])

                time.sleep(0.3)  # rate limit

            except Exception as e:
                trade["status"] = "failed"
                trade["error"]  = str(e)
                failed.append(trade)
                logger.error("[CryptoPF] order %s %s failed: %s", side, sym, e)

        return {
            "dry_run":          False,
            "exchange":         primary_ex,
            "coinbase_usdc":    round(coinbase_usdc, 2),
            "total_value":      total_value_usd,
            "executed":         len(executed),
            "failed":           len(failed),
            "trades_executed":  executed,
            "trades_failed":    failed,
        }


# Singleton
crypto_portfolio_service = CryptoPortfolioService()
