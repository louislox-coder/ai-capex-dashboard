#!/usr/bin/env python3
"""
Fetches daily market caps + live 10Y US Treasury yield (^TNX via yfinance)
and quarterly fundamentals (SEC EDGAR XBRL), merges Clean-Core / SOTP / ASC 842
overrides from data/overrides.json, and writes data/live_ledger.json.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
OVERRIDES_PATH = ROOT / "data" / "overrides.json"
OUT_PATH = ROOT / "data" / "live_ledger.json"

SEC_USER_AGENT = os.environ.get(
    "SEC_USER_AGENT",
    "AIInfraValuationDashboard contact@example.com",
)
SEC_HEADERS = {"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"}

XBRL_TAGS = {
    "equity": [
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ],
    "debt": [
        "LongTermDebtNoncurrent",
        "LongTermDebtAndCapitalLeaseObligations",
        "LongTermDebt",
    ],
    "net_income": ["NetIncomeLoss"],
    "ebit": ["OperatingIncomeLoss"],
    "capex": [
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
    ],
}


def parse_date(s: str):
    return datetime.strptime(s, "%Y-%m-%d").date()


def fetch_sec_facts(cik: str) -> dict[str, Any] | None:
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik.zfill(10)}.json"
    try:
        resp = requests.get(url, headers=SEC_HEADERS, timeout=25)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        print(f"[WARN] SEC EDGAR fetch failed for CIK {cik}: {exc}")
        return None


def extract_latest_instant(facts: dict[str, Any], tags: list[str]) -> dict[str, Any] | None:
    us_gaap = facts.get("facts", {}).get("us-gaap", {})
    for tag in tags:
        units = us_gaap.get(tag, {}).get("units", {}).get("USD", [])
        if not units:
            continue
        by_end: dict[str, dict[str, Any]] = {}
        for row in units:
            if row.get("form") not in ("10-K", "10-Q"):
                continue
            end, filed, val = row.get("end"), row.get("filed", ""), row.get("val")
            if not end or val is None:
                continue
            if end not in by_end or filed > by_end[end]["filed"]:
                by_end[end] = {"end": end, "filed": filed, "val": float(val)}
        if not by_end:
            continue
        dates = sorted(by_end.keys())
        latest = by_end[dates[-1]]
        latest_dt = parse_date(latest["end"])
        prior = None
        for d in reversed(dates[:-1]):
            if 340 <= (latest_dt - parse_date(d)).days <= 390:
                prior = by_end[d]
                break
        return {
            "tag": tag,
            "end": latest["end"],
            "filed": latest["filed"],
            "val_b": round(latest["val"] / 1e9, 3),
            "prior_val_b": round(prior["val"] / 1e9, 3) if prior else None,
        }
    return None


def extract_ttm_duration(facts: dict[str, Any], tags: list[str]) -> dict[str, Any] | None:
    us_gaap = facts.get("facts", {}).get("us-gaap", {})
    for tag in tags:
        units = us_gaap.get(tag, {}).get("units", {}).get("USD", [])
        if not units:
            continue
        by_span: dict[tuple[str, str], dict[str, Any]] = {}
        for row in units:
            if row.get("form") not in ("10-K", "10-Q"):
                continue
            start, end, val = row.get("start"), row.get("end"), row.get("val")
            if not start or not end or val is None:
                continue
            key = (start, end)
            filed = row.get("filed", "")
            if key not in by_span or filed > by_span[key]["filed"]:
                days = (parse_date(end) - parse_date(start)).days
                by_span[key] = {
                    "start": start,
                    "end": end,
                    "days": days,
                    "filed": filed,
                    "val": float(val),
                    "form": row.get("form"),
                }

        entries = list(by_span.values())
        fys = [e for e in entries if e["form"] == "10-K" and 350 <= e["days"] <= 380]
        if not fys:
            continue
        fys.sort(key=lambda e: e["end"])
        latest_fy = fys[-1]
        fy_end_dt = parse_date(latest_fy["end"])

        ytds = [
            e
            for e in entries
            if e["form"] == "10-Q"
            and 75 <= e["days"] <= 295
            and 0 <= (parse_date(e["start"]) - fy_end_dt).days <= 10
            and parse_date(e["end"]) > fy_end_dt
        ]
        if not ytds:
            return {
                "tag": tag,
                "end": latest_fy["end"],
                "method": "10-K_FY",
                "val_b": round(latest_fy["val"] / 1e9, 3),
            }

        ytds.sort(key=lambda e: e["end"])
        ytd_curr = ytds[-1]
        curr_start_dt = parse_date(ytd_curr["start"])
        curr_end_dt = parse_date(ytd_curr["end"])

        prev_matches = [
            e
            for e in entries
            if abs(e["days"] - ytd_curr["days"]) <= 12
            and 350 <= (curr_end_dt - parse_date(e["end"])).days <= 380
            and 350 <= (curr_start_dt - parse_date(e["start"])).days <= 380
        ]
        if not prev_matches:
            continue
        prev_matches.sort(key=lambda e: e["filed"])
        ytd_prev = prev_matches[-1]

        ttm = latest_fy["val"] + ytd_curr["val"] - ytd_prev["val"]
        return {
            "tag": tag,
            "end": ytd_curr["end"],
            "method": "FY+YTD_curr-YTD_prev",
            "val_b": round(ttm / 1e9, 3),
        }
    return None


def fetch_market_quote(ticker: str) -> tuple[float | None, float | None]:
    try:
        tk = yf.Ticker(ticker)
        fi = tk.fast_info
        mcap = fi.get("market_cap")
        price = fi.get("last_price")
        if not mcap:
            info = tk.info or {}
            mcap = info.get("marketCap")
            price = price or info.get("regularMarketPrice")
        return (round(mcap / 1e9, 2) if mcap else None, round(float(price), 2) if price else None)
    except Exception as exc:
        print(f"[WARN] yfinance fetch failed for {ticker}: {exc}")
        return None, None


def fetch_ust_10y() -> float | None:
    """Fetches live 10-Year US Treasury Yield (%) from Yahoo Finance ^TNX."""
    try:
        hist = yf.Ticker("^TNX").history(period="5d")
        if hist is not None and not hist.empty:
            val = float(hist["Close"].dropna().iloc[-1])
            # ^TNX quotes in percentage points (e.g., 5.04) or occasionally 10x (50.4)
            if val > 20.0:
                val /= 10.0
            if 0.5 <= val <= 15.0:
                return round(val, 2)
    except Exception as exc:
        print(f"[WARN] ^TNX 10Y Treasury fetch failed: {exc}")
    return None


def main() -> None:
    overrides = json.loads(OVERRIDES_PATH.read_text(encoding="utf-8"))
    prev_ledger = json.loads(OUT_PATH.read_text(encoding="utf-8")) if OUT_PATH.exists() else {}
    prev_cos = prev_ledger.get("companies", {})
    prev_macro = prev_ledger.get("macro", {})

    # Live 10Y US Treasury Yield (Gap #2 Excess-ROE anchor)
    ust_10y = fetch_ust_10y()
    if ust_10y is None:
        ust_10y = prev_macro.get(
            "ust_10y_pct",
            overrides.get("macro_fallback", {}).get("ust_10y_pct", 5.04),
        )

    override_period = overrides["as_of_period"]
    companies_out: dict[str, Any] = {}
    new_filing_alerts: list[str] = []

    for ticker, cfg in overrides["companies"].items():
        fb = cfg["fallback"]
        prev = prev_cos.get(ticker, {})

        mcap_b, spot_px = fetch_market_quote(ticker)
        if mcap_b is None:
            mcap_b = prev.get("mktCap", fb["mktCap"])

        facts = fetch_sec_facts(cfg["cik"])
        time.sleep(0.25)

        eq_info = extract_latest_instant(facts, XBRL_TAGS["equity"]) if facts else None
        debt_info = extract_latest_instant(facts, XBRL_TAGS["debt"]) if facts else None
        ni_info = extract_ttm_duration(facts, XBRL_TAGS["net_income"]) if facts else None
        ebit_info = extract_ttm_duration(facts, XBRL_TAGS["ebit"]) if facts else None
        capex_info = extract_ttm_duration(facts, XBRL_TAGS["capex"]) if facts else None

        eq_b = eq_info["val_b"] if eq_info else prev.get("eq26", fb["eq26"])
        prior_eq_b = eq_info["prior_val_b"] if eq_info else None
        avg_eq_b = round((eq_b + prior_eq_b) / 2, 3) if prior_eq_b else eq_b
        debt_b = debt_info["val_b"] if debt_info else prev.get("debt26", fb["debt26"])
        gaap_ni_b = ni_info["val_b"] if ni_info else prev.get("gaapNI", fb["gaapNI"])
        ebit_b = ebit_info["val_b"] if ebit_info else None
        ttm_capex_b = capex_info["val_b"] if capex_info else prev.get("ttmCapex", fb["ttmCapex"])
        filing_end = (eq_info or {}).get("end") or override_period

        needs_override_review = filing_end > override_period
        if needs_override_review:
            new_filing_alerts.append(f"{ticker} ({filing_end})")

        mode = cfg["clean_core_mode"]
        if mode == "ebit_etr" and ebit_b is not None:
            core_ni_b = round(ebit_b * (1.0 - cfg["effective_tax_rate"]) + cfg.get("net_interest_b", 0.0), 2)
        elif mode == "delta":
            adj = cfg["ni_adjustment_b"] if not needs_override_review else 0.0
            core_ni_b = round(gaap_ni_b + adj, 2)
        else:
            core_ni_b = prev.get("coreNI", fb["coreNI"])

        spot_pb = round(mcap_b / eq_b, 2)
        ttm_roe_gaap = round((gaap_ni_b / avg_eq_b) * 100, 1)
        ttm_roe_core_end = round((core_ni_b / eq_b) * 100, 1)

        companies_out[ticker] = {
            "mktCap": round(mcap_b, 1),
            "spotPrice": spot_px,
            "eq26": round(eq_b, 1),
            "debt26": round(debt_b, 1),
            "spotPB": spot_pb,
            "gaapNI": round(gaap_ni_b, 1),
            "coreNI": round(core_ni_b, 1),
            "ttmROE": ttm_roe_gaap,
            "coreEndROE": ttm_roe_core_end,
            "ttmCapex": round(ttm_capex_b, 1),
            "divRate": cfg["div_payout_ratio"],
            "netStakes": cfg.get("net_stakes_b", 0.0),
            "onBsLeases": cfg.get("on_bs_leases_b", 0.0),
            "unstartedLeases": cfg.get("unstarted_leases_b", 0.0),
            "jvRvg": cfg.get("jv_rvg_b", 0.0),
            "filingEnd": filing_end,
            "needsOverrideReview": needs_override_review,
            "adjustmentNote": cfg["adjustment_note"],
        }

    tot_capex = sum(c["ttmCapex"] for c in companies_out.values()) or 1.0
    for c in companies_out.values():
        c["capexShare"] = round(c["ttmCapex"] / tot_capex, 4)

    ledger = {
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "overrides_as_of": override_period,
        "new_filing_alerts": new_filing_alerts,
        "macro": {
            "ust_10y_pct": ust_10y,
        },
        "companies": companies_out,
        "rpo_providers": overrides["rpo_providers"],
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Wrote {OUT_PATH} ({ledger['updated_utc']} | 10Y UST: {ust_10y:.2f}%)")
    if new_filing_alerts:
        print(f"[ACTION NEEDED] Newer 10-Q/10-K detected — review data/overrides.json: {', '.join(new_filing_alerts)}")


if __name__ == "__main__":
    main()
