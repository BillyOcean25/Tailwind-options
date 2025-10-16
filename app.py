"""
AI Premium Collector — Naked Put Screener (v1.1, hardened)
- Pulls live(ish) prices via yfinance
- Scans 7–14 DTE puts with target delta band
- Computes POP (≈ N(d2)), annualized premium yield
- Ranks and saves results to CSV
"""

import math
import datetime as dt
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd
import yfinance as yf

# -----------------------------
# Config — tweak to your taste
# -----------------------------
TICKERS = ["TSLA", "MSFT", "NVDA", "META", "GOOGL"]
MIN_DTE = 7
MAX_DTE = 14
TARGET_DELTA_RANGE = (-0.30, -0.15)     # short put delta ~ [-0.30, -0.15]
MIN_OPEN_INTEREST = 50                  # liquidity floor
RISK_FREE_RATE = 0.045                  # annualized proxy (update occasionally)
MAX_RESULTS_PER_TICKER = 3              # top ideas per name
MARGIN_FACTOR = 0.20                    # crude Reg-T style estimate (NOT broker-accurate)

# -----------------------------------------
# Safe converters (handle NaN/None/strings)
# -----------------------------------------
def safe_float(x, default=0.0):
    try:
        if x is None:
            return default
        if isinstance(x, (float, int)):
            return float(x) if not (isinstance(x, float) and math.isnan(x)) else default
        v = float(x)
        return v if not math.isnan(v) else default
    except Exception:
        return default

def safe_int(x, default=0):
    f = safe_float(x, None)
    if f is None:
        return default
    try:
        return int(f)
    except Exception:
        return default

# -----------------------------------------
# Black–Scholes tools (put delta, POP ≈ N(d2))
# -----------------------------------------
def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def bs_put_delta(S: float, K: float, T: float, r: float, sigma: float) -> float:
    if sigma <= 0 or T <= 0 or S <= 0 or K <= 0:
        # crude edge case behavior
        return -1.0 if K > S else 0.0
    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    # Put delta = N(d1) - 1
    return _norm_cdf(d1) - 1.0

def bs_pop_put_otm(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """
    Approx POP for short put = Prob[S_T > K] under risk-neutral = N(d2).
    """
    if sigma <= 0 or T <= 0 or S <= 0 or K <= 0:
        return 1.0 if S > K else 0.0
    d2 = (math.log(S / K) + (r - 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    return _norm_cdf(d2)

# -----------------------------------------
# Dataclass
# -----------------------------------------
@dataclass
class PutCandidate:
    ticker: str
    expiry: str
    dte: int
    spot: float
    strike: float
    bid: float
    ask: float
    mark: float
    iv: float
    delta: float
    pop: float
    prem_yield_annualized: float
    margin_est: float
    oi: int
    volume: int
    score: float

# -----------------------------------------
# Data helpers
# -----------------------------------------
def get_current_price(ticker: str) -> Optional[float]:
    try:
        t = yf.Ticker(ticker)
        # fast_info is usually lowest-latency; fall back to 1m bars
        price = t.fast_info.get("last_price", None)
        if price is None:
            hist = t.history(period="1d", interval="1m")
            if not hist.empty:
                price = float(hist["Close"].iloc[-1])
        return float(price) if price is not None else None
    except Exception as e:
        print(f"[{ticker}] price error: {e}")
        return None

def pick_expiries_in_window(ticker: str, min_dte=MIN_DTE, max_dte=MAX_DTE) -> List[str]:
    try:
        t = yf.Ticker(ticker)
        exps = t.options
        if not exps:
            return []
        today = dt.date.today()
        selected = []
        for e in exps:
            try:
                d = dt.date.fromisoformat(e)
                dte = (d - today).days
                if min_dte <= dte <= max_dte:
                    selected.append(e)
            except Exception:
                continue
        return selected
    except Exception as e:
        print(f"[{ticker}] expiries error: {e}")
        return []

def fetch_put_chain(ticker: str, expiry: str) -> Optional[pd.DataFrame]:
    try:
        t = yf.Ticker(ticker)
        chain = t.option_chain(expiry)
        puts = chain.puts.copy()

        # Normalize IV to decimal if needed
        if "impliedVolatility" in puts.columns:
            ivcol = puts["impliedVolatility"]
            # If IV looks like percentages, scale down
            if safe_float(ivcol.max(), 0) > 3.0:
                puts["impliedVolatility"] = ivcol / 100.0

        return puts
    except Exception as e:
        print(f"[{ticker}] chain error {expiry}: {e}")
        return None

# -----------------------------------------
# Core evaluation / ranking
# -----------------------------------------
def evaluate_puts(
    ticker: str,
    puts_df: pd.DataFrame,
    spot: float,
    expiry: str,
    r: float = RISK_FREE_RATE,
    min_oi: int = MIN_OPEN_INTEREST,
) -> List[PutCandidate]:
    today = dt.date.today()
    dte = (dt.date.fromisoformat(expiry) - today).days
    dte = max(dte, 1)  # avoid zero/negative
    T = dte / 365.0

    out: List[PutCandidate] = []
    if puts_df is None or puts_df.empty or spot is None or spot <= 0:
        return out

    # Ensure expected columns exist (avoid KeyErrors)
    for col in ["strike", "bid", "ask", "impliedVolatility", "openInterest", "volume"]:
        if col not in puts_df.columns:
            puts_df[col] = np.nan

    for _, row in puts_df.iterrows():
        strike = safe_float(row.get("strike"), np.nan)
        bid = safe_float(row.get("bid"), 0.0)
        ask = safe_float(row.get("ask"), 0.0)
        iv  = safe_float(row.get("impliedVolatility"), float("nan"))
        oi  = safe_int(row.get("openInterest"), 0)
        vol = safe_int(row.get("volume"), 0)

        # Basic validity checks
        if (strike is None) or (isinstance(strike, float) and math.isnan(strike)) or strike <= 0:
            continue
        if iv is None or (isinstance(iv, float) and (math.isnan(iv) or iv <= 0)):
            continue
        if oi < min_oi:
            continue
        if bid <= 0 and ask <= 0:
            continue

        # Use mid or the non-zero side as mark
        if bid > 0 and ask > 0:
            mark = (bid + ask) / 2.0
        else:
            mark = max(bid, ask)

        # Greeks & POP
        delta = bs_put_delta(spot, strike, T, r, iv)
        if not (TARGET_DELTA_RANGE[0] <= delta <= TARGET_DELTA_RANGE[1]):
            continue

        pop = bs_pop_put_otm(spot, strike, T, r, iv)

        # Annualized yield on premium vs strike, using mark
        prem = max(mark, 0.01)
        prem_yield_annualized = (prem / strike) * (365.0 / dte)

        # Crude margin estimate (do NOT use for live trading decisions)
        if strike < spot:
            margin_est = max(MARGIN_FACTOR * spot * 100, (spot - strike) * 100)
        else:
            margin_est = MARGIN_FACTOR * spot * 100

        # Score: prefer higher POP & yield; penalize wide spreads
        spread = max(ask - bid, 0.0)
        spread_penalty = (spread / prem) if prem > 0 else 1.0
        score = (pop * 0.6 + prem_yield_annualized * 0.4) / (1 + 0.5 * spread_penalty)

        out.append(
            PutCandidate(
                ticker=ticker,
                expiry=expiry,
                dte=dte,
                spot=spot,
                strike=strike,
                bid=bid,
                ask=ask,
                mark=mark,
                iv=iv,
                delta=delta,
                pop=pop,
                prem_yield_annualized=prem_yield_annualized,
                margin_est=margin_est,
                oi=oi,
                volume=vol,
                score=score,
            )
        )

    out.sort(key=lambda c: c.score, reverse=True)
    return out

def scan_ticker(ticker: str) -> List[PutCandidate]:
    spot = get_current_price(ticker)
    if spot is None:
        print(f"[{ticker}] Could not fetch current price.")
        return []
    expiries = pick_expiries_in_window(ticker, MIN_DTE, MAX_DTE)
    if not expiries:
        print(f"[{ticker}] No expiries in {MIN_DTE}-{MAX_DTE} DTE window.")
        return []

    candidates: List[PutCandidate] = []
    for e in expiries:
        puts = fetch_put_chain(ticker, e)
        cands = evaluate_puts(ticker, puts, spot, e)
        candidates.extend(cands)

    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates[:MAX_RESULTS_PER_TICKER]

def run_scan(tickers: List[str]) -> pd.DataFrame:
    all_rows: List[dict] = []
    for tk in tickers:
        try:
            best = scan_ticker(tk)
            for c in best:
                all_rows.append({
                    "Ticker": c.ticker,
                    "Spot": round(c.spot, 2),
                    "Expiry": c.expiry,
                    "DTE": c.dte,
                    "Strike": c.strike,
                    "Bid": round(c.bid, 2),
                    "Ask": round(c.ask, 2),
                    "Mark": round(c.mark, 2),
                    "IV_%": round(c.iv * 100, 2),
                    "Delta": round(c.delta, 3),
                    "POP_OTM_%": round(c.pop * 100, 1),
                    "Prem_Yield_Ann_%": round(c.prem_yield_annualized * 100, 1),
                    "OI": c.oi,
                    "Vol": c.volume,
                    "Margin_Est_$": int(c.margin_est),
                    "Score": round(c.score, 4),
                    "Eff_Buy_Price_if_Assigned": round(c.strike - c.mark, 2),
                })
        except Exception as e:
            print(f"[{tk}] scan error: {e}")

    df = pd.DataFrame(all_rows)
    if not df.empty:
        df = df.sort_values(by=["Score", "POP_OTM_%", "Prem_Yield_Ann_%"], ascending=False)
    return df

# -----------------------------------------
# CLI / main
# -----------------------------------------
if __name__ == "__main__":
    print("Scanning… (tickers:", ", ".join(TICKERS), ")")
    df = run_scan(TICKERS)
    if df.empty:
        print("No candidates found in the given window and filters.")
    else:
        pd.set_option("display.max_columns", None)
        print(df.to_string(index=False))
        now = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        outpath = f"naked_put_screen_{now}.csv"
        df.to_csv(outpath, index=False)
        print(f"\nSaved results to {outpath}")

