"""
The week in numbers for the QuantOS Brief: measured facts only, no forecasts.

India comes from the stored daily candles and analytics artifacts (refreshed by the daily jobs); global markets from
Yahoo Finance. Every block is optional: a missing input drops that block, never the email.
"""

from __future__ import annotations

import datetime as dt
import logging

import pandas as pd

from quantos_platform.analytics import load_daily, read_json
from quantos_platform.analytics.brief import _regime

log = logging.getLogger(__name__)

INDIA = {"NIFTY_50": "NIFTY 50", "NIFTY_BANK": "NIFTY BANK", "SENSEX": "SENSEX", "NIFTY_MIDCAP_100": "NIFTY Midcap 100"}
SECTORS = {"NIFTY_IT": "IT", "NIFTY_AUTO": "Auto", "NIFTY_PHARMA": "Pharma", "NIFTY_FMCG": "FMCG", "NIFTY_METAL": "Metal",
           "NIFTY_ENERGY": "Energy", "NIFTY_REALTY": "Realty", "NIFTY_PSU_BANK": "PSU Bank", "NIFTY_FIN_SERVICE": "Financials"}
GLOBAL = {"^GSPC": "S&P 500", "^IXIC": "Nasdaq", "^DJI": "Dow Jones", "^FTSE": "FTSE 100", "^GDAXI": "DAX",
          "^N225": "Nikkei 225", "^HSI": "Hang Seng"}
ASSETS = {"CL=F": "Crude oil (WTI)", "GC=F": "Gold", "INR=X": "USD/INR", "^TNX": "US 10-year yield"}


def weekly_change(close: pd.Series, as_of: dt.date) -> dict | None:
    """Last close on or before `as_of` against the last close of the previous calendar week."""
    s = close.dropna()
    s = s[s.index.date <= as_of]
    if len(s) < 2:
        return None
    last_day = s.index[-1]
    week_start = (last_day - pd.Timedelta(days=last_day.weekday())).normalize()
    before = s[s.index < week_start]
    if before.empty:
        return None
    prev, last = float(before.iloc[-1]), float(s.iloc[-1])
    return {"last": last, "prev": prev, "change": last / prev - 1, "as_of": last_day.date().isoformat()}


def _india(as_of: dt.date) -> tuple[list[dict], list[dict], dict | None]:
    rows, sectors, vix = [], [], None
    for sym, name in {**INDIA, **SECTORS}.items():
        try:
            w = weekly_change(load_daily(sym)["close"], as_of)
        except Exception as exc:  # noqa: BLE001 - a missing index drops its row only
            log.info("weekly: %s skipped (%s)", sym, exc)
            continue
        if w:
            (rows if sym in INDIA else sectors).append({"name": name, **w})
    try:
        vix = weekly_change(load_daily("INDIA_VIX")["close"], as_of)
    except Exception:  # noqa: BLE001
        pass
    sectors.sort(key=lambda r: r["change"], reverse=True)
    return rows, sectors, vix


def _yahoo(tickers: dict[str, str], as_of: dt.date) -> list[dict]:
    try:
        import yfinance as yf

        data = yf.download(list(tickers), period="1mo", interval="1d", auto_adjust=False, progress=False, threads=False)
        closes = data["Close"]
    except Exception as exc:  # noqa: BLE001 - no internet / Yahoo down: the email goes out without this block
        log.warning("weekly: Yahoo Finance unavailable (%s)", exc)
        return []
    out = []
    for t, name in tickers.items():
        if t not in closes:
            continue
        w = weekly_change(closes[t], as_of)
        if w:
            out.append({"name": name, "ticker": t, **w})
    return out


def _quant() -> dict:
    vol = read_json("volatility_nifty_50.json") or {}
    risk = read_json("risk.json") or {}
    tail = (risk.get("tail") or {}).get("NIFTY_50") or {}
    now = risk.get("now") or {}
    regime = _regime("NIFTY_50")
    rv = (vol.get("realized_now") or {}).get("close")
    rv_pct = (vol.get("realized_percentile") or {}).get("close")
    var95 = ((tail.get("fhs") or {}).get("0.95") or {}).get("var")
    return {
        "realized_vol": rv,                       # annualised, last 21 sessions
        "realized_vol_pct": rv_pct,               # where that sits in its own history (0-1)
        "regime": regime.get("regime"),
        "regime_streak": regime.get("streak"),
        "var95": var95,                           # 1-day 95% loss level (filtered historical simulation)
        "close": tail.get("close"),
        "avg_corr_pct": now.get("avg_corr_pct"),  # how much sectors move together vs history (0-1)
        "turbulence_pct": now.get("turbulence_pct"),
    }


def _drawdown(as_of: dt.date) -> float | None:
    try:
        c = load_daily("NIFTY_50")["close"]
    except Exception:  # noqa: BLE001
        return None
    c = c[c.index.date <= as_of].tail(252)
    return float(c.iloc[-1] / c.max() - 1) if len(c) else None


def _next_week(as_of: dt.date) -> list[dict]:
    cal = read_json("news_calendar.json") or {}
    end = as_of + dt.timedelta(days=8)
    keep = []
    for e in cal.get("events") or []:
        try:
            d = dt.date.fromisoformat(e["date"])
        except (KeyError, ValueError):
            continue
        if as_of < d <= end and (e.get("impact") in (None, "High") or e.get("kind") != "Global macro"):
            keep.append({"date": e["date"], "title": e.get("title", ""), "country": e.get("country", ""), "why": e.get("why", "")})
    keep.sort(key=lambda e: e["date"])
    return keep[:10]


def build(as_of: dt.date | None = None) -> dict:
    as_of = as_of or dt.date.today()
    india, sectors, vix = _india(as_of)
    return {
        "as_of": as_of.isoformat(),
        "india": india,
        "sectors": sectors,
        "vix": vix,
        "global": _yahoo(GLOBAL, as_of),
        "assets": _yahoo(ASSETS, as_of),
        "quant": {**_quant(), "drawdown": _drawdown(as_of)},
        "next_week": _next_week(as_of),
    }
