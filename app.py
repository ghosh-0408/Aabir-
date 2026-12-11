"""
Institutional 1:3 Forex & Commodities AI Web App (Streamlit Cloud)
------------------------------------------------------------------
Deploy for free on Streamlit Community Cloud (share.streamlit.io).
Runs 100% in the cloud with zero laptop RAM/SSD usage.
Central Bank Stances and Commodity Biases are automatically derived
from live market news, economic calendar surprises, and macro flows.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import re
import time
from typing import Literal, Optional
import urllib.parse
import urllib.request
import warnings
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

warnings.filterwarnings("ignore", category=FutureWarning)

st.set_page_config(
    page_title="1:3 Institutional Forex & Commodities AI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

Mode = Literal["intraday", "swing"]
Impact = Literal["HIGH", "MEDIUM", "LOW"]
PolicyStance = Literal["HAWKISH", "NEUTRAL", "DOVISH"]


@dataclass(frozen=True)
class ModeConfig:
    mode: Mode
    interval: str
    htf_interval: str
    lookback_period: str
    htf_lookback: str
    ema_fast: int
    ema_mid: int
    ema_slow: int
    rsi_period: int
    adx_period: int
    adx_min: float
    atr_period: int
    atr_sl_mult: float
    atr_sl_cap: float
    news_blackout_before_min: int
    news_blackout_after_min: int
    enforce_killzone: bool
    rr_ratio: float = 3.0
    be_r_trigger: float = 1.5


CONFIGS: dict[Mode, ModeConfig] = {
    "intraday": ModeConfig(
        mode="intraday", interval="15m", htf_interval="1h",
        lookback_period="30d", htf_lookback="60d",
        ema_fast=20, ema_mid=50, ema_slow=200, rsi_period=14, adx_period=14,
        adx_min=20.0, atr_period=14, atr_sl_mult=2.0, atr_sl_cap=2.8,
        news_blackout_before_min=45, news_blackout_after_min=60,
        enforce_killzone=True, rr_ratio=3.0, be_r_trigger=1.5,
    ),
    "swing": ModeConfig(
        mode="swing", interval="1d", htf_interval="1wk",
        lookback_period="2y", htf_lookback="5y",
        ema_fast=20, ema_mid=50, ema_slow=200, rsi_period=14, adx_period=14,
        adx_min=22.0, atr_period=14, atr_sl_mult=2.0, atr_sl_cap=3.0,
        news_blackout_before_min=120, news_blackout_after_min=90,
        enforce_killzone=False, rr_ratio=3.0, be_r_trigger=1.5,
    ),
}

ASSET_LABELS: dict[str, str] = {
    "EURUSD=X": "EUR/USD",
    "GBPUSD=X": "GBP/USD",
    "USDJPY=X": "USD/JPY",
    "AUDUSD=X": "AUD/USD",
    "USDCAD=X": "USD/CAD",
    "GC=F": "Gold (XAU)",
    "SI=F": "Silver (XAG)",
    "HG=F": "Copper",
    "CL=F": "Crude Oil (WTI)",
}
WATCHLIST = list(ASSET_LABELS.keys())
COMMODITY_TICKERS = {"GC=F", "SI=F", "HG=F", "CL=F"}
MAX_USD_CORRELATED_SIGNALS = 2


@dataclass
class EconomicEvent:
    currency: str
    title: str
    timestamp_utc: datetime
    impact: Impact
    forecast: Optional[float] = None
    previous: Optional[float] = None
    actual: Optional[float] = None
    higher_is_bullish: bool = True


@dataclass
class FundamentalReport:
    pair: str
    bias: Literal["BULLISH", "BEARISH", "NEUTRAL"]
    net_score: float
    news_blocked: bool
    reason: str


@dataclass
class TradeSignal:
    pair: str
    label: str
    action: Literal["BUY", "SELL", "WAIT"]
    htf_trend: str
    trend: str
    fundamental_bias: str
    price: float
    adx: float
    rsi: float
    pdh: Optional[float]
    pdl: Optional[float]
    stop_loss: Optional[float]
    breakeven_trigger: Optional[float]
    take_profit: Optional[float]
    stop_dist_label: Optional[str]
    target_dist_label: Optional[str]
    lot_size: Optional[float]
    confidence: str
    reason: str
    bias_score: int = 0
    readiness_pct: int = 0
    proj_dir: Optional[Literal["LONG", "SHORT"]] = None
    proj_sl: Optional[float] = None
    proj_be: Optional[float] = None
    proj_tp: Optional[float] = None
    proj_lots: Optional[float] = None
    is_projected: bool = False


def _parse_cal_number(val: object) -> Optional[float]:
    if val is None:
        return None
    s = str(val).strip().replace("%", "").replace("K", "").replace("M", "").replace("B", "")
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _format_countdown(seconds: float) -> str:
    total_mins = max(0, int(seconds // 60))
    days, rem = divmod(total_mins, 1440)
    hours, mins = divmod(rem, 60)
    if days > 0:
        return f"in {days}d {hours}h {mins}m"
    if hours > 0:
        return f"in {hours}h {mins}m"
    return f"in {mins}m"


@st.cache_data(ttl=120, show_spinner=False)
def fetch_live_calendar() -> list[EconomicEvent]:
    urls = [
        "https://nfs.faireconomy.media/ff_calendar_thisweek.json",
        "https://nfs.faireconomy.media/ff_calendar_nextweek.json",
    ]
    events: list[EconomicEvent] = []
    seen_keys: set[tuple[str, str, str]] = set()
    for url in urls:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            for item in raw:
                impact_str = str(item.get("impact", "Low")).upper()
                if impact_str not in ("HIGH", "MEDIUM", "LOW"):
                    continue
                dt = datetime.fromisoformat(item["date"]).astimezone(timezone.utc)
                title = str(item.get("title", ""))
                ccy = str(item.get("country", "")).upper()
                dedup_key = (ccy, title, dt.isoformat())
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)
                inverse = any(k in title.lower() for k in ("unemployment", "jobless", "inventories"))
                events.append(
                    EconomicEvent(
                        currency=ccy,
                        title=title,
                        timestamp_utc=dt,
                        impact=impact_str,  # type: ignore[arg-type]
                        forecast=_parse_cal_number(item.get("forecast")),
                        previous=_parse_cal_number(item.get("previous")),
                        actual=_parse_cal_number(item.get("actual")),
                        higher_is_bullish=not inverse,
                    )
                )
        except Exception:
            continue
    return events


@st.cache_data(ttl=120, show_spinner=False)
def fetch_dxy_and_yield_bias() -> tuple[float, str]:
    score = 0.0
    notes: list[str] = []
    try:
        for sym, label in [("DX-Y.NYB", "DXY"), ("^TNX", "US10Y")]:
            df = yf.download(sym, period="15d", interval="1h", progress=False, auto_adjust=True)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df.dropna()
            if len(df) >= 55:
                c = df["Close"]
                e20 = float(c.ewm(span=20, adjust=False).mean().iloc[-1])
                e50 = float(c.ewm(span=50, adjust=False).mean().iloc[-1])
                last = float(c.iloc[-1])
                if last > e20 > e50:
                    score += 1.0
                    notes.append(f"{label} UP ({last:.2f})")
                elif last < e20 < e50:
                    score -= 1.0
                    notes.append(f"{label} DOWN ({last:.2f})")
                else:
                    notes.append(f"{label} FLAT ({last:.2f})")
    except Exception:
        pass
    return score, (" | ".join(notes) if notes else "DXY/US10Y unavailable")


def _fetch_google_news_rss(query: str, max_items: int = 12) -> list[str]:
    encoded = urllib.parse.quote(query)
    url = f"https://news.google.com/rss/search?q={encoded}&hl=en-US&gl=US&ceid=US:en"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    headlines: list[str] = []
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            xml_bytes = resp.read()
        root = ET.fromstring(xml_bytes)
        for item in root.findall(".//item")[:max_items]:
            title_el = item.find("title")
            if title_el is not None and title_el.text:
                clean = re.sub(r"\s+-\s+[^-]+$", "", title_el.text.strip())
                if clean:
                    headlines.append(clean)
    except Exception:
        pass
    return headlines


def _fetch_yf_headlines(tickers: list[str], max_per_ticker: int = 4) -> list[str]:
    headlines: list[str] = []
    for sym in tickers:
        try:
            news_items = yf.Ticker(sym).news or []
            for item in news_items[:max_per_ticker]:
                content = item.get("content") if isinstance(item, dict) else None
                title = (
                    content.get("title")
                    if isinstance(content, dict) and content.get("title")
                    else (item.get("title") if isinstance(item, dict) else None)
                )
                if title:
                    headlines.append(str(title).strip())
        except Exception:
            continue
    return headlines


def _score_headline_sentiment(headlines: list[str], entity_terms: tuple[str, ...], bull_terms: tuple[str, ...], bear_terms: tuple[str, ...]) -> tuple[float, list[str]]:
    score = 0.0
    matched: list[str] = []
    for h in headlines:
        hl = h.lower()
        if not any(t in hl for t in entity_terms):
            continue
        b_hits = sum(1 for w in bull_terms if w in hl)
        s_hits = sum(1 for w in bear_terms if w in hl)
        if b_hits > s_hits:
            score += 1.0
            matched.append(h)
        elif s_hits > b_hits:
            score -= 1.0
            matched.append(h)
    return score, matched[:3]


@st.cache_data(ttl=300, show_spinner=False)
def fetch_auto_market_stances(events_key: int, dxy_score: float) -> tuple[dict[str, PolicyStance], dict[str, float], dict[str, list[str]]]:
    _ = events_key
    events = fetch_live_calendar()
    now_utc = datetime.now(timezone.utc)

    cb_headlines = _fetch_google_news_rss(
        '(Fed OR "Federal Reserve" OR ECB OR BOE OR BOJ OR RBA OR "Bank of Canada") (rate OR hawkish OR dovish OR inflation OR cut OR hike) when:3d',
        max_items=20,
    ) + _fetch_yf_headlines(["DX-Y.NYB", "EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X", "USDCAD=X"], max_per_ticker=3)

    comm_headlines = _fetch_google_news_rss(
        '(gold OR silver OR copper OR "crude oil" OR WTI OR OPEC) (price OR rally OR drop OR supply OR demand OR inventory) when:2d',
        max_items=20,
    ) + _fetch_yf_headlines(["GC=F", "SI=F", "HG=F", "CL=F"], max_per_ticker=4)

    hawk_words = ("hawkish", "rate hike", "hike", "tighten", "higher for longer", "hot inflation", "sticky inflation", "hold rates", "pause cuts", "strong jobs", "beats")
    dove_words = ("dovish", "rate cut", "cut rates", "easing", "pivot", "cooling inflation", "slowdown", "recession", "weak jobs", "stimulus", "misses")

    ccy_terms: dict[str, tuple[str, ...]] = {
        "USD": ("fed", "fomc", "powell", "usd", "dollar", "u.s. inflation", "us cpi", "payroll"),
        "EUR": ("ecb", "lagarde", "eurozone", "eur/usd", "euro "),
        "GBP": ("boe", "bank of england", "bailey", "uk inflation", "gbp", "pound"),
        "JPY": ("boj", "bank of japan", "ueda", "yen", "japan inflation", "usd/jpy"),
        "AUD": ("rba", "reserve bank of australia", "aussie", "aud"),
        "CAD": ("boc", "bank of canada", "loonie", "cad"),
    }

    stances: dict[str, PolicyStance] = {}
    evidence: dict[str, list[str]] = {}

    for ccy, terms in ccy_terms.items():
        news_score, hits = _score_headline_sentiment(cb_headlines, terms, hawk_words, dove_words)

        cal_score = 0.0
        for ev in events:
            if ev.currency != ccy or ev.actual is None or ev.forecast is None or "inventories" in ev.title.lower():
                continue
            age_h = (now_utc - ev.timestamp_utc).total_seconds() / 3600.0
            if 0 <= age_h <= 72:
                diff = ev.actual - ev.forecast
                if not ev.higher_is_bullish:
                    diff = -diff
                w = 1.5 if ev.impact == "HIGH" else (0.75 if ev.impact == "MEDIUM" else 0.25)
                cal_score += w if diff > 0 else (-w if diff < 0 else 0.0)

        macro_adj = (0.5 * dxy_score) if ccy == "USD" else 0.0
        total = news_score + cal_score + macro_adj
        if total >= 1.0:
            stances[ccy] = "HAWKISH"
        elif total <= -1.0:
            stances[ccy] = "DOVISH"
        else:
            stances[ccy] = "NEUTRAL"
        evidence[ccy] = hits

    comm_bull = ("rally", "surge", "jump", "gain", "bullish", "safe haven", "safe-haven", "supply cut", "opec cut", "draw", "shortage", "record high", "stimulus", "demand")
    comm_bear = ("drop", "fall", "slump", "tumble", "selloff", "bearish", "glut", "oversupply", "inventory build", "weak demand", "slowdown", "strong dollar")

    comm_terms: dict[str, tuple[str, ...]] = {
        "GC=F": ("gold", "xau", "bullion"),
        "SI=F": ("silver", "xag"),
        "HG=F": ("copper", "industrial metal"),
        "CL=F": ("oil", "wti", "crude", "opec", "brent"),
    }

    comm_bias: dict[str, float] = {}
    for sym, terms in comm_terms.items():
        raw_score, hits = _score_headline_sentiment(comm_headlines, terms, comm_bull, comm_bear)
        if sym in ("GC=F", "SI=F") and dxy_score < 0:
            raw_score += 0.5
        elif sym in ("GC=F", "SI=F") and dxy_score > 0:
            raw_score -= 0.5

        if sym == "CL=F":
            for ev in events:
                if "crude oil inventories" in ev.title.lower() and ev.actual is not None and ev.forecast is not None:
                    age_h = (now_utc - ev.timestamp_utc).total_seconds() / 3600.0
                    if 0 <= age_h <= 72:
                        raw_score += 1.0 if ev.actual < ev.forecast else (-1.0 if ev.actual > ev.forecast else 0.0)

        clamped = max(-2.0, min(2.0, round(raw_score * 2.0) / 2.0))
        comm_bias[sym] = clamped
        evidence[ASSET_LABELS[sym]] = hits

    seen: set[str] = set()
    unique_news: list[str] = []
    for h in cb_headlines + comm_headlines:
        if h not in seen:
            seen.add(h)
            unique_news.append(h)
    evidence["_ALL_HEADLINES"] = unique_news[:12]
    return stances, comm_bias, evidence


@st.cache_data(ttl=90, show_spinner=False)
def load_yfinance(ticker: str, interval: str, period: str) -> pd.DataFrame:
    df = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()


class FundamentalAnalyzer:
    def __init__(
        self,
        central_bank_stance: dict[str, PolicyStance],
        commodity_outlook: dict[str, float],
        events: list[EconomicEvent],
        dxy_yield_usd_score: float = 0.0,
    ) -> None:
        self.stance = central_bank_stance
        self.commodity_outlook = commodity_outlook
        self.events = events
        self.dxy_yield_usd_score = dxy_yield_usd_score

    @staticmethod
    def _parse_pair(pair: str) -> tuple[str, str]:
        clean = pair.replace("=X", "").replace("/", "").upper()
        return (clean[:3], clean[3:6]) if len(clean) >= 6 else (clean, "USD")

    def _currency_score(self, ccy: str, now_utc: datetime) -> float:
        score = 0.0
        stance = self.stance.get(ccy, "NEUTRAL")
        if stance == "HAWKISH":
            score += 2.0
        elif stance == "DOVISH":
            score -= 2.0
        if ccy == "USD":
            score += self.dxy_yield_usd_score
        for ev in self.events:
            if ev.currency != ccy or ev.actual is None or ev.forecast is None:
                continue
            if "inventories" in ev.title.lower():
                continue
            age_hours = (now_utc - ev.timestamp_utc).total_seconds() / 3600.0
            if 0 <= age_hours <= 24:
                diff = ev.actual - ev.forecast
                if not ev.higher_is_bullish:
                    diff = -diff
                weight = 2.0 if ev.impact == "HIGH" else (1.0 if ev.impact == "MEDIUM" else 0.5)
                score += weight if diff > 0 else (-weight if diff < 0 else 0.0)
        return score

    def _oil_inventory_score(self, now_utc: datetime) -> float:
        score = 0.0
        for ev in self.events:
            if "crude oil inventories" not in ev.title.lower() or ev.actual is None or ev.forecast is None:
                continue
            age_hours = (now_utc - ev.timestamp_utc).total_seconds() / 3600.0
            if 0 <= age_hours <= 24:
                score += 2.0 if ev.actual < ev.forecast else (-2.0 if ev.actual > ev.forecast else 0.0)
        return score

    def analyze_asset(self, ticker: str, now_utc: datetime, mode: Mode) -> FundamentalReport:
        cfg = CONFIGS[mode]
        if ticker in COMMODITY_TICKERS:
            for ev in self.events:
                is_usd_high = ev.currency == "USD" and ev.impact == "HIGH"
                is_oil_inv = ticker == "CL=F" and "crude oil inventories" in ev.title.lower()
                if not (is_usd_high or is_oil_inv):
                    continue
                mins = (ev.timestamp_utc - now_utc).total_seconds() / 60.0
                if -cfg.news_blackout_after_min <= mins <= cfg.news_blackout_before_min:
                    timing = f"in {int(mins)}m" if mins >= 0 else f"{int(-mins)}m ago"
                    return FundamentalReport(ticker, "NEUTRAL", 0.0, True, f"NEWS GUARD: {ev.currency} '{ev.title}' ({timing})")
            usd_score = self._currency_score("USD", now_utc)
            macro_score = self.commodity_outlook.get(ticker, 0.0)
            oil_inv = self._oil_inventory_score(now_utc) if ticker == "CL=F" else 0.0
            net = round(-usd_score + macro_score + oil_inv, 2)
            bias: Literal["BULLISH", "BEARISH", "NEUTRAL"] = "BULLISH" if net >= 1.5 else ("BEARISH" if net <= -1.5 else "NEUTRAL")
            return FundamentalReport(ticker, bias, net, False, f"USD ({usd_score:+.1f}) inv + Macro ({macro_score:+.1f}) -> {bias}")

        base, quote = self._parse_pair(ticker)
        for ev in self.events:
            if ev.currency not in (base, quote) or ev.impact != "HIGH":
                continue
            mins = (ev.timestamp_utc - now_utc).total_seconds() / 60.0
            if -cfg.news_blackout_after_min <= mins <= cfg.news_blackout_before_min:
                timing = f"in {int(mins)}m" if mins >= 0 else f"{int(-mins)}m ago"
                return FundamentalReport(ticker, "NEUTRAL", 0.0, True, f"NEWS GUARD: {ev.currency} '{ev.title}' ({timing})")
        base_score = self._currency_score(base, now_utc)
        quote_score = self._currency_score(quote, now_utc)
        net = round(base_score - quote_score, 2)
        bias = "BULLISH" if net >= 1.5 else ("BEARISH" if net <= -1.5 else "NEUTRAL")
        return FundamentalReport(ticker, bias, net, False, f"{base} ({base_score:+.1f}) vs {quote} ({quote_score:+.1f}) -> {bias}")


def _asset_precision(ticker: str) -> tuple[float, int, str]:
    if ticker in ("GC=F", "CL=F"):
        return 1.0, 2, "$"
    if ticker in ("SI=F", "HG=F"):
        return 0.01, 3, "c"
    if "JPY" in ticker.upper():
        return 0.01, 3, "p"
    return 0.0001, 5, "p"


def in_killzone(now_utc: datetime) -> tuple[bool, str]:
    h = now_utc.hour
    if 7 <= h < 12:
        return True, "LONDON KILLZONE (Active)"
    if 12 <= h < 16:
        return True, "LONDON/NY OVERLAP (Peak)"
    return False, "OFF-SESSION (Low Liquidity)"


def usd_direction_of(ticker: str, action: Literal["BUY", "SELL", "WAIT"]) -> Optional[str]:
    if action == "WAIT":
        return None
    if ticker in COMMODITY_TICKERS or ticker.endswith("USD=X"):
        return "SHORT_USD" if action == "BUY" else "LONG_USD"
    if ticker.startswith("USD"):
        return "LONG_USD" if action == "BUY" else "SHORT_USD"
    return None


def compute_pdh_pdl(htf_df: Optional[pd.DataFrame], df: pd.DataFrame) -> tuple[Optional[float], Optional[float]]:
    src = htf_df if (htf_df is not None and len(htf_df) >= 48) else df
    if len(src) < 30:
        return None, None
    if isinstance(src.index, pd.DatetimeIndex):
        dates = src.index.date
        unique_days = sorted(set(dates))
        if len(unique_days) >= 2:
            prev_slice = src[dates == unique_days[-2]]
            if not prev_slice.empty:
                return float(prev_slice["High"].max()), float(prev_slice["Low"].min())
    prior = src.iloc[-48:-24] if len(src) >= 48 else src.iloc[:-1]
    return float(prior["High"].max()), float(prior["Low"].min())


def add_indicators(df: pd.DataFrame, cfg: ModeConfig) -> pd.DataFrame:
    data = df.copy()
    close, high, low = data["Close"], data["High"], data["Low"]
    data["EMA_fast"] = close.ewm(span=cfg.ema_fast, adjust=False).mean()
    data["EMA_mid"] = close.ewm(span=cfg.ema_mid, adjust=False).mean()
    data["EMA_slow"] = close.ewm(span=cfg.ema_slow, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / cfg.rsi_period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / cfg.rsi_period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    data["RSI"] = 100 - (100 / (1 + rs))

    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    data["ATR"] = tr.ewm(alpha=1 / cfg.atr_period, adjust=False).mean()

    up_move, down_move = high.diff(), -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr_smooth = tr.ewm(alpha=1 / cfg.adx_period, adjust=False).mean().replace(0, np.nan)
    plus_di = 100 * pd.Series(plus_dm, index=data.index).ewm(alpha=1 / cfg.adx_period, adjust=False).mean() / atr_smooth
    minus_di = 100 * pd.Series(minus_dm, index=data.index).ewm(alpha=1 / cfg.adx_period, adjust=False).mean() / atr_smooth
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    data["ADX"] = dx.ewm(alpha=1 / cfg.adx_period, adjust=False).mean()
    return data


def detect_trend(row: pd.Series, cfg: ModeConfig) -> Literal["UPTREND", "DOWNTREND", "BOUNCE", "PULLBACK", "CHOPPY"]:
    if pd.isna(row["ADX"]) or row["ADX"] < cfg.adx_min:
        return "CHOPPY"
    c, e20, e50, e200 = row["Close"], row["EMA_fast"], row["EMA_mid"], row["EMA_slow"]
    if c > e200:
        if c < e20 and c < e50:
            return "PULLBACK"
        if e20 > e50 and c >= e50:
            return "UPTREND"
    if c < e200:
        if c > e20 and c > e50:
            return "BOUNCE"
        if e20 < e50 and c <= e50:
            return "DOWNTREND"
    return "CHOPPY"


def compute_bias_and_readiness(
    htf_trend: str,
    trend: str,
    fund_bias: str,
    adx_val: float,
    rsi_val: float,
    adx_min: float,
    news_blocked: bool,
    session_ok: bool,
    action: str,
) -> tuple[int, int]:
    """Returns (bias_score [-100..+100], readiness_pct [0..100])."""
    score = 0
    score += 35 if htf_trend == "UPTREND" else (-35 if htf_trend == "DOWNTREND" else 0)
    score += 35 if trend == "UPTREND" else (-35 if trend == "DOWNTREND" else 0)
    score += 20 if fund_bias == "BULLISH" else (-20 if fund_bias == "BEARISH" else 0)
    if rsi_val >= 55:
        score += 10
    elif rsi_val <= 45:
        score -= 10
    score = max(-100, min(100, score))

    if news_blocked:
        return score, 0
    if action in ("BUY", "SELL"):
        return score, 100

    ready = 15 if session_ok else 5
    if adx_val >= adx_min:
        ready += 25
    if htf_trend in ("UPTREND", "DOWNTREND") and htf_trend == trend:
        ready += 35
        if (htf_trend == "UPTREND" and fund_bias != "BEARISH") or (htf_trend == "DOWNTREND" and fund_bias != "BULLISH"):
            ready += 15
    elif htf_trend in ("UPTREND", "DOWNTREND") or trend in ("UPTREND", "DOWNTREND"):
        ready += 15
    return score, min(95, ready)


def compute_currency_strength(
    charts: dict[str, pd.DataFrame],
    stance: dict[str, PolicyStance],
    dxy_score: float,
) -> pd.DataFrame:
    """Ranks USD, EUR, GBP, JPY, AUD, CAD from strongest to weakest using live price ROC + CB stance."""
    raw: dict[str, float] = {ccy: 0.0 for ccy in ["USD", "EUR", "GBP", "JPY", "AUD", "CAD"]}
    pair_map = [
        ("EURUSD=X", "EUR", "USD"),
        ("GBPUSD=X", "GBP", "USD"),
        ("USDJPY=X", "USD", "JPY"),
        ("AUDUSD=X", "AUD", "USD"),
        ("USDCAD=X", "USD", "CAD"),
    ]
    for sym, base, quote in pair_map:
        df = charts.get(sym)
        if df is not None and len(df) >= 16:
            c0 = float(df["Close"].iloc[-16])
            c1 = float(df["Close"].iloc[-1])
            pct = ((c1 - c0) / c0) * 100.0 if c0 else 0.0
            raw[base] += pct * 10.0
            raw[quote] -= pct * 10.0

    for ccy, st_val in stance.items():
        if ccy in raw:
            raw[ccy] += 1.5 if st_val == "HAWKISH" else (-1.5 if st_val == "DOVISH" else 0.0)
    raw["USD"] += dxy_score * 0.75

    rows = [{"Currency": k, "Strength": round(v, 2)} for k, v in raw.items()]
    return pd.DataFrame(rows).sort_values("Strength", ascending=True)


def generate_signal(
    ticker: str,
    df: pd.DataFrame,
    htf_df: Optional[pd.DataFrame],
    fundamental: FundamentalAnalyzer,
    mode: Mode,
    account_balance: float,
    risk_pct: float,
    now_utc: datetime,
) -> tuple[TradeSignal, pd.DataFrame]:
    cfg = CONFIGS[mode]
    label = ASSET_LABELS.get(ticker, ticker)
    pip, decimals, unit = _asset_precision(ticker)
    f_report = fundamental.analyze_asset(ticker, now_utc, mode)
    ind = add_indicators(df, cfg)
    curr, prev = ind.iloc[-1], ind.iloc[-2]
    price = float(curr["Close"])
    adx_val = float(curr["ADX"]) if not pd.isna(curr["ADX"]) else 0.0
    rsi_val = float(curr["RSI"]) if not pd.isna(curr["RSI"]) else 50.0
    trend = detect_trend(curr, cfg) if len(ind) >= cfg.ema_slow + 5 else "CHOPPY"
    pdh, pdl = compute_pdh_pdl(htf_df, df)

    htf_trend = trend
    if htf_df is not None and len(htf_df) >= cfg.ema_slow + 5:
        htf_ind = add_indicators(htf_df, cfg)
        htf_trend = detect_trend(htf_ind.iloc[-1], cfg)

    session_ok, session_name = in_killzone(now_utc)
    if not cfg.enforce_killzone:
        session_ok = True

    risk_cash = account_balance * (risk_pct / 100.0)
    atr = float(curr["ATR"]) if not pd.isna(curr["ATR"]) else 0.0

    def _calc_lots(stop_dist: float) -> float:
        if stop_dist <= 0:
            return 0.01
        if ticker in COMMODITY_TICKERS:
            return max(0.01, round(risk_cash / (stop_dist * 100.0), 2))
        pip_val = 10.0 if not ticker.upper().startswith("USD") else (1000.0 / price if "JPY" in ticker.upper() else 10.0 / price)
        return max(0.01, round(risk_cash / ((stop_dist / pip) * pip_val), 2))

    # Compute projected 1:3 levels whenever 1H & 15m are aligned (even while stalking)
    proj_dir: Optional[Literal["LONG", "SHORT"]] = None
    proj_sl = proj_be = proj_tp = proj_lots = None
    if atr > 0 and htf_trend == trend and trend in ("UPTREND", "DOWNTREND"):
        if trend == "UPTREND":
            swing_low = float(ind["Low"].iloc[-10:].min())
            p_dist = min(max(cfg.atr_sl_mult * atr, (price - swing_low) + 0.2 * atr), cfg.atr_sl_cap * atr)
            proj_dir = "LONG"
            proj_sl = round(price - p_dist, decimals)
            proj_be = round(price + p_dist * cfg.be_r_trigger, decimals)
            proj_tp = round(price + p_dist * cfg.rr_ratio, decimals)
            proj_lots = _calc_lots(p_dist)
        else:
            swing_high = float(ind["High"].iloc[-10:].max())
            p_dist = min(max(cfg.atr_sl_mult * atr, (swing_high - price) + 0.2 * atr), cfg.atr_sl_cap * atr)
            proj_dir = "SHORT"
            proj_sl = round(price + p_dist, decimals)
            proj_be = round(price - p_dist * cfg.be_r_trigger, decimals)
            proj_tp = round(price - p_dist * cfg.rr_ratio, decimals)
            proj_lots = _calc_lots(p_dist)

    def _wait(reason: str, conf: str = "LOW") -> tuple[TradeSignal, pd.DataFrame]:
        b_score, r_pct = compute_bias_and_readiness(
            htf_trend, trend, f_report.bias, adx_val, rsi_val, cfg.adx_min,
            f_report.news_blocked, session_ok, "WAIT",
        )
        return TradeSignal(
            ticker, label, "WAIT", htf_trend, trend, f_report.bias,
            round(price, decimals), round(adx_val, 1), round(rsi_val, 1),
            round(pdh, decimals) if pdh else None, round(pdl, decimals) if pdl else None,
            None, None, None, None, None, None, conf, reason,
            b_score, r_pct, proj_dir, proj_sl, proj_be, proj_tp, proj_lots, proj_dir is not None,
        ), ind

    if f_report.news_blocked:
        return _wait(f_report.reason, "NONE")
    if cfg.enforce_killzone and not session_ok:
        return _wait(f"{session_name} - waiting for 11:00-20:00 Dubai GST", "NONE")
    if len(ind) < cfg.ema_slow + 5:
        return _wait("Not enough candles for 200 EMA.")
    if np.isnan(atr) or atr <= 0 or adx_val < cfg.adx_min:
        return _wait(f"Low trend strength (ADX {adx_val:.1f} < {cfg.adx_min})", "NONE")
    if trend == "BOUNCE":
        return _wait(f"Counter-trend BOUNCE above EMA 20/50 below EMA 200 — NO SHORT (ADX {adx_val:.1f})", "NONE")
    if trend == "PULLBACK":
        return _wait(f"Counter-trend PULLBACK below EMA 20/50 above EMA 200 — NO LONG (ADX {adx_val:.1f})", "NONE")
    if trend == "CHOPPY":
        return _wait(f"EMA transition / mixed structure (ADX {adx_val:.1f})", "NONE")
    if htf_trend != trend:
        return _wait(f"MTF mismatch ({cfg.htf_interval}={htf_trend} vs {cfg.interval}={trend})")

    candle_range = max(float(curr["High"] - curr["Low"]), 1e-9)
    lower_wick = min(float(curr["Open"]), price) - float(curr["Low"])
    upper_wick = float(curr["High"]) - max(float(curr["Open"]), price)
    prior_5_low = float(ind["Low"].iloc[-6:-1].min())
    prior_5_high = float(ind["High"].iloc[-6:-1].max())

    swept_low = float(curr["Low"]) < prior_5_low or float(curr["Low"]) <= float(curr["EMA_fast"])
    bull_rejection = (lower_wick / candle_range >= 0.35) or (price > float(prev["High"]))
    if trend == "UPTREND" and swept_low and bull_rejection and price > float(curr["Open"]) and price > float(curr["EMA_fast"]) and (40.0 <= rsi_val <= 68.0):
        if f_report.bias == "BEARISH":
            return _wait("Tech BUY blocked: Fundamental conflict (BEARISH)")
        swing_low = float(ind["Low"].iloc[-10:].min())
        stop_dist = min(max(cfg.atr_sl_mult * atr, (price - swing_low) + 0.2 * atr), cfg.atr_sl_cap * atr)
        if pdh is not None and price < pdh and (pdh - price) < (1.5 * stop_dist):
            return _wait(f"Blocked by PDH ({round(pdh, decimals)}) < 1.5R away")
        conf = "HIGH" if (f_report.bias == "BULLISH" and adx_val >= 25) else "MEDIUM"
        dist_units = stop_dist / pip
        b_score, r_pct = compute_bias_and_readiness(
            htf_trend, trend, f_report.bias, adx_val, rsi_val, cfg.adx_min,
            False, session_ok, "BUY",
        )
        sl_p = round(price - stop_dist, decimals)
        be_p = round(price + stop_dist * cfg.be_r_trigger, decimals)
        tp_p = round(price + stop_dist * cfg.rr_ratio, decimals)
        lots = _calc_lots(stop_dist)
        return TradeSignal(
            ticker, label, "BUY", htf_trend, trend, f_report.bias,
            round(price, decimals), round(adx_val, 1), round(rsi_val, 1),
            round(pdh, decimals) if pdh else None, round(pdl, decimals) if pdl else None,
            sl_p, be_p, tp_p, f"{dist_units:.1f}{unit}", f"{dist_units * cfg.rr_ratio:.1f}{unit}",
            lots, conf, f"Liquidity Sweep BUY ({conf} | Fund: {f_report.bias})",
            b_score, r_pct, "LONG", sl_p, be_p, tp_p, lots, False,
        ), ind

    swept_high = float(curr["High"]) > prior_5_high or float(curr["High"]) >= float(curr["EMA_fast"])
    bear_rejection = (upper_wick / candle_range >= 0.35) or (price < float(prev["Low"]))
    if trend == "DOWNTREND" and swept_high and bear_rejection and price < float(curr["Open"]) and price < float(curr["EMA_fast"]) and (32.0 <= rsi_val <= 60.0):
        if f_report.bias == "BULLISH":
            return _wait("Tech SELL blocked: Fundamental conflict (BULLISH)")
        swing_high = float(ind["High"].iloc[-10:].max())
        stop_dist = min(max(cfg.atr_sl_mult * atr, (swing_high - price) + 0.2 * atr), cfg.atr_sl_cap * atr)
        if pdl is not None and price > pdl and (price - pdl) < (1.5 * stop_dist):
            return _wait(f"Blocked by PDL ({round(pdl, decimals)}) < 1.5R away")
        conf = "HIGH" if (f_report.bias == "BEARISH" and adx_val >= 25) else "MEDIUM"
        dist_units = stop_dist / pip
        b_score, r_pct = compute_bias_and_readiness(
            htf_trend, trend, f_report.bias, adx_val, rsi_val, cfg.adx_min,
            False, session_ok, "SELL",
        )
        sl_p = round(price + stop_dist, decimals)
        be_p = round(price - stop_dist * cfg.be_r_trigger, decimals)
        tp_p = round(price - stop_dist * cfg.rr_ratio, decimals)
        lots = _calc_lots(stop_dist)
        return TradeSignal(
            ticker, label, "SELL", htf_trend, trend, f_report.bias,
            round(price, decimals), round(adx_val, 1), round(rsi_val, 1),
            round(pdh, decimals) if pdh else None, round(pdl, decimals) if pdl else None,
            sl_p, be_p, tp_p, f"{dist_units:.1f}{unit}", f"{dist_units * cfg.rr_ratio:.1f}{unit}",
            lots, conf, f"Liquidity Sweep SELL ({conf} | Fund: {f_report.bias})",
            b_score, r_pct, "SHORT", sl_p, be_p, tp_p, lots, False,
        ), ind

    return _wait(f"MTF aligned ({trend}); waiting for liquidity sweep + rejection")


def apply_correlation_guard(signals: list[TradeSignal]) -> tuple[list[TradeSignal], dict[str, int]]:
    counts = {"LONG_USD": 0, "SHORT_USD": 0}
    guarded: list[TradeSignal] = []
    for s in signals:
        usd_dir = usd_direction_of(s.pair, s.action)
        if usd_dir is not None:
            if counts[usd_dir] >= MAX_USD_CORRELATED_SIGNALS:
                guarded.append(
                    TradeSignal(
                        s.pair, s.label, "WAIT", s.htf_trend, s.trend, s.fundamental_bias,
                        s.price, s.adx, s.rsi, s.pdh, s.pdl, None, None, None, None, None, None,
                        "LOW", f"USD Correlation Guard ({usd_dir} cap {MAX_USD_CORRELATED_SIGNALS}/{MAX_USD_CORRELATED_SIGNALS})",
                        s.bias_score, s.readiness_pct, s.proj_dir, s.proj_sl, s.proj_be, s.proj_tp, s.proj_lots, True,
                    )
                )
                continue
            counts[usd_dir] += 1
        guarded.append(s)
    return guarded, counts


def build_plotly_chart(ind: pd.DataFrame, s: TradeSignal) -> go.Figure:
    recent = ind.tail(80)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=recent.index, y=recent["Close"], name="Price", line=dict(color="#f9fafb", width=2)))
    fig.add_trace(go.Scatter(x=recent.index, y=recent["EMA_fast"], name="EMA20", line=dict(color="#38bdf8", width=1.3)))
    fig.add_trace(go.Scatter(x=recent.index, y=recent["EMA_mid"], name="EMA50", line=dict(color="#f59e0b", width=1.3)))
    fig.add_trace(go.Scatter(x=recent.index, y=recent["EMA_slow"], name="EMA200", line=dict(color="#a855f7", width=1.1, dash="dot")))

    sl_val = s.stop_loss or s.proj_sl
    be_val = s.breakeven_trigger or s.proj_be
    tp_val = s.take_profit or s.proj_tp
    prefix = "Proj " if (s.action == "WAIT" and sl_val is not None) else ""

    if sl_val and tp_val and be_val:
        opacity = 0.08 if s.action == "WAIT" else 0.16
        fig.add_hrect(y0=min(s.price, sl_val), y1=max(s.price, sl_val), fillcolor=f"rgba(239,68,68,{opacity})", line_width=0)
        fig.add_hrect(y0=min(s.price, tp_val), y1=max(s.price, tp_val), fillcolor=f"rgba(16,185,129,{opacity})", line_width=0)
        fig.add_hline(y=sl_val, line_dash="dash", line_color="#ef4444", annotation_text=f"{prefix}SL {sl_val}", annotation_font_size=10)
        fig.add_hline(y=be_val, line_dash="dot", line_color="#fde68a", annotation_text=f"{prefix}BE {be_val}", annotation_font_size=10)
        fig.add_hline(y=tp_val, line_dash="dash", line_color="#10b981", annotation_text=f"{prefix}TP {tp_val}", annotation_font_size=10)

    bias_tag = "LONG" if s.bias_score >= 30 else ("SHORT" if s.bias_score <= -30 else "FLAT")
    fig.update_layout(
        title=dict(text=f"{s.label} | {s.action} | {bias_tag} ({s.bias_score:+d}%)", font=dict(size=13)),
        template="plotly_dark",
        height=315,
        margin=dict(l=10, r=10, t=55, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, font=dict(size=10)),
    )
    return fig


def build_strength_chart(strength_df: pd.DataFrame) -> go.Figure:
    colors = ["#10b981" if v >= 0.5 else ("#ef4444" if v <= -0.5 else "#6b7280") for v in strength_df["Strength"]]
    fig = go.Figure(
        go.Bar(
            x=strength_df["Strength"],
            y=strength_df["Currency"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.2f}" for v in strength_df["Strength"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Live Currency Strength (Strongest vs Weakest)",
        template="plotly_dark",
        height=230,
        margin=dict(l=10, r=30, t=40, b=10),
        xaxis=dict(zeroline=True, zerolinecolor="#9ca3af", title="Relative Strength Score"),
        yaxis=dict(title=""),
    )
    return fig


# ---------------------------------------------------------------------------
# Live Data + Auto-Macro Ingestion
# ---------------------------------------------------------------------------
now_utc = datetime.now(timezone.utc)
dubai_str = (now_utc + timedelta(hours=4)).strftime("%H:%M:%S GST")

with st.sidebar:
    st.header("Agent Controls")
    mode: Mode = st.radio("Trading Mode", ["intraday", "swing"], index=0, horizontal=True)
    news_window_label = st.radio(
        "News Countdown Window",
        ["24 Hours", "3 Days", "7 Days"],
        index=2,
        horizontal=True,
    )
    news_window_hours = {"24 Hours": 24, "3 Days": 72, "7 Days": 168}[news_window_label]
    auto_refresh = st.checkbox("Auto-Refresh (every 2 mins)", value=True)
    if st.button("Scan Market Now", use_container_width=True):
        st.cache_data.clear()

    with st.expander("Exness Lot Size Settings", expanded=False):
        st.caption("Used only to calculate exact Exness lot sizes for each 1:3 signal.")
        balance = st.number_input("Exness Account Balance ($)", min_value=100.0, value=10_000.0, step=500.0)
        risk_pct = st.slider("Risk per Trade (%)", min_value=0.25, max_value=2.0, value=1.0, step=0.25)

cfg = CONFIGS[mode]

with st.spinner("Scanning live Forex, Commodities, DXY/10Y, News & Economic Calendar..."):
    events = fetch_live_calendar()
    dxy_score, dxy_summary = fetch_dxy_and_yield_bias()
    stance, comm_bias, news_evidence = fetch_auto_market_stances(len(events), dxy_score)
    macro = FundamentalAnalyzer(stance, comm_bias, events, dxy_score)

    raw_signals: list[TradeSignal] = []
    charts: dict[str, pd.DataFrame] = {}
    for ticker in WATCHLIST:
        df = load_yfinance(ticker, cfg.interval, cfg.lookback_period)
        htf_df = load_yfinance(ticker, cfg.htf_interval, cfg.htf_lookback)
        if not df.empty:
            sig, ind = generate_signal(ticker, df, htf_df, macro, mode, balance, risk_pct, now_utc)
            raw_signals.append(sig)
            charts[ticker] = ind

    signals, usd_counts = apply_correlation_guard(raw_signals)
    strength_df = compute_currency_strength(charts, stance, dxy_score)

with st.sidebar:
    st.divider()
    st.subheader("Live Central Bank Stance (Auto)")
    st.caption("Derived automatically from live news, calendar surprises & DXY/US10Y.")
    for ccy in ["USD", "EUR", "GBP", "JPY", "AUD", "CAD"]:
        st_val = stance.get(ccy, "NEUTRAL")
        badge = "🟢" if st_val == "HAWKISH" else ("🔴" if st_val == "DOVISH" else "⚪")
        st.markdown(f"{badge} **{ccy}**: `{st_val}`")

    st.subheader("Live Commodity Bias (Auto)")
    for sym in ["GC=F", "SI=F", "HG=F", "CL=F"]:
        val = comm_bias.get(sym, 0.0)
        badge = "🟢" if val > 0 else ("🔴" if val < 0 else "⚪")
        st.markdown(f"{badge} **{ASSET_LABELS[sym]}**: `{val:+.1f}`")

    with st.expander("Live News Headlines Used"):
        headlines = news_evidence.get("_ALL_HEADLINES", [])
        if headlines:
            for h in headlines:
                st.caption(f"• {h}")
        else:
            st.caption("No recent RSS/Yahoo headlines returned; using calendar + DXY/10Y.")

st.title("Institutional 1:3 Forex & Commodities AI Agent")
sess_ok, sess_name = in_killzone(now_utc)
usd_used = max(usd_counts["LONG_USD"], usd_counts["SHORT_USD"])

c1, c2, c3, c4 = st.columns(4)
c1.metric("Session", sess_name if cfg.enforce_killzone else "SWING 24/7", dubai_str)
c2.metric("Macro Flow", dxy_summary)
c3.metric("USD Risk Cap", f"{usd_used} / {MAX_USD_CORRELATED_SIGNALS}")
c4.metric("1R Risk -> +3R Reward", f"${balance * risk_pct / 100:,.0f} -> ${balance * risk_pct / 100 * 3:,.0f}")

upcoming_events = sorted(
    [
        ev for ev in events
        if (ev.impact in ("HIGH", "MEDIUM") or "crude oil inventories" in ev.title.lower())
        and 0 <= (ev.timestamp_utc - now_utc).total_seconds() <= news_window_hours * 3600
    ],
    key=lambda e: e.timestamp_utc,
)
next_high = next((e for e in upcoming_events if e.impact == "HIGH" or "crude oil inventories" in e.title.lower()), None)
if next_high is not None:
    cd_str = _format_countdown((next_high.timestamp_utc - now_utc).total_seconds())
    st.warning(f"Next High-Impact News: **{next_high.currency} — {next_high.title}** ({cd_str})")
else:
    st.info(f"No High-Impact Forex or Crude Oil Inventory releases in the next {news_window_label}.")

if upcoming_events:
    with st.expander(f"Upcoming Economic Calendar ({len(upcoming_events)} events in next {news_window_label})", expanded=False):
        cal_rows = [
            {
                "Countdown": _format_countdown((ev.timestamp_utc - now_utc).total_seconds()),
                "Time (GST)": (ev.timestamp_utc + timedelta(hours=4)).strftime("%a %d %b %H:%M"),
                "Currency": ev.currency,
                "Impact": ev.impact,
                "Event": ev.title,
                "Forecast": ev.forecast if ev.forecast is not None else "-",
                "Previous": ev.previous if ev.previous is not None else "-",
            }
            for ev in upcoming_events[:15]
        ]
        st.dataframe(pd.DataFrame(cal_rows), use_container_width=True, hide_index=True)

active = [s for s in signals if s.action in ("BUY", "SELL")]
if active:
    st.subheader("Active 1:3 Trade Signals")
    cols = st.columns(len(active))
    for idx, s in enumerate(active):
        with cols[idx]:
            fn = st.success if s.action == "BUY" else st.error
            fn(
                f"**{s.label} — {s.action} ({s.confidence})**\n\n"
                f"Entry: `{s.price}` | Lots: `{s.lot_size}`\n\n"
                f"SL (-1R): `{s.stop_loss}` ({s.stop_dist_label}) | BE (+1.5R): `{s.breakeven_trigger}` | TP (+3R): `{s.take_profit}` ({s.target_dist_label})"
            )

# Suggestion 2: Live Currency Strength Meter
st.plotly_chart(build_strength_chart(strength_df), use_container_width=True)

# Suggestion 1 + 4: 3x3 Long vs Short Trend Heatmap + Setup Readiness + Projected 1:3 Plan
st.subheader("Market Trend Heatmap & Setup Readiness")
heat_cols = st.columns(3)
for idx, s in enumerate(signals):
    with heat_cols[idx % 3]:
        if s.bias_score >= 40:
            dir_badge = f"🟢 LONG BIAS ({s.bias_score:+d}%)"
        elif s.bias_score <= -40:
            dir_badge = f"🔴 SHORT BIAS ({s.bias_score:+d}%)"
        elif abs(s.bias_score) >= 15:
            dir_badge = f"🟡 MIXED / PULLBACK ({s.bias_score:+d}%)"
        else:
            dir_badge = f"⚪ CHOPPY / NEUTRAL ({s.bias_score:+d}%)"

        with st.container(border=True):
            st.markdown(f"**{s.label}** — `{s.price}` &nbsp;|&nbsp; {dir_badge}")
            st.progress(s.readiness_pct / 100.0, text=f"Setup Readiness: {s.readiness_pct}% | {s.htf_trend} / {s.trend} | Fund: {s.fundamental_bias}")
            if s.proj_dir and s.proj_sl and s.proj_be and s.proj_tp:
                tag = "ACTIVE" if s.action in ("BUY", "SELL") else "Projected"
                st.caption(
                    f"**{tag} 1:3 {s.proj_dir}** | Lots: `{s.proj_lots}` | "
                    f"SL: `{s.proj_sl}` | BE: `{s.proj_be}` | TP: `{s.proj_tp}`"
                )
            else:
                st.caption(s.reason)

with st.expander("Detailed Signal Table (Raw View)", expanded=False):
    table_df = pd.DataFrame([
        {
            "Asset": s.label, "Signal": s.action, "Price": s.price,
            f"{cfg.htf_interval.upper()}/{cfg.interval.upper()}": f"{s.htf_trend} / {s.trend}",
            "Fund": s.fundamental_bias, "ADX/RSI": f"{s.adx} / {s.rsi}",
            "SL (-1R)": f"{s.stop_loss} ({s.stop_dist_label})" if s.stop_loss else (f"Proj {s.proj_sl}" if s.proj_sl else "-"),
            "BE (+1.5R)": f"{s.breakeven_trigger}" if s.breakeven_trigger else (f"Proj {s.proj_be}" if s.proj_be else "-"),
            "TP (+3R)": f"{s.take_profit} ({s.target_dist_label})" if s.take_profit else (f"Proj {s.proj_tp}" if s.proj_tp else "-"),
            "Lots": s.lot_size if s.lot_size else (s.proj_lots if s.proj_lots else "-"),
            "Reasoning": s.reason,
        }
        for s in signals
    ])
    st.dataframe(table_df, use_container_width=True, hide_index=True)

# Keep exact 3x3 Line Graph layout with projected 1:3 zones
st.subheader("Live Interactive Charts")
chart_cols = st.columns(3)
for idx, s in enumerate(signals):
    if s.pair in charts:
        with chart_cols[idx % 3]:
            st.plotly_chart(build_plotly_chart(charts[s.pair], s), use_container_width=True)

if auto_refresh:
    if hasattr(st, "fragment"):
        @st.fragment(run_every=120)
        def _auto_refresh_heartbeat() -> None:
            st.caption("Auto-refresh active (every 2 mins, non-blocking).")
            if "last_frag_tick" not in st.session_state:
                st.session_state["last_frag_tick"] = time.time()
            elif time.time() - st.session_state["last_frag_tick"] >= 115:
                st.session_state["last_frag_tick"] = time.time()
                st.rerun()

        _auto_refresh_heartbeat()
    else:
        st.caption("Auto-refresh requires Streamlit >= 1.37; click 'Scan Market Now' to refresh.")
