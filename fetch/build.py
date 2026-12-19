"""產生 docs/data.json。

  python -m fetch.build          # 抓真實資料
  python -m fetch.build --mock   # 用模擬資料（不連網，測試畫面用）
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os

import numpy as np
import pandas as pd

from . import indicators as ind

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _clean(v):
    if isinstance(v, (float, np.floating)):
        return None if not math.isfinite(float(v)) else round(float(v), 4)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    return v


def _ser(s: pd.Series, nd=3):
    return [None if (x is None or not np.isfinite(x)) else round(float(x), nd) for x in s.to_numpy(dtype=float)]


def _ds(dates):
    return [d.strftime("%Y-%m-%d") for d in pd.to_datetime(dates)]


def _align(dates: pd.Series, df: pd.DataFrame | None, col: str, ffill=False) -> pd.Series:
    if df is None or df.empty:
        return pd.Series(np.nan, index=dates.index)
    s = df.drop_duplicates("date").set_index("date")[col].sort_index()
    if ffill:
        s = s.reindex(s.index.union(dates)).ffill()
    return dates.map(s).astype(float)


def build(raw: dict, cfg: dict) -> dict:
    px = ind.adjust_splits(raw["price"], cfg["splits"])
    px = px.dropna(subset=["close"]).reset_index(drop=True)
    dates = px["date"]
    t = ind.technicals(px)
    last = px.iloc[-1]
    prev = px.iloc[-2]

    holdings = cfg["holdings"]
    top = holdings["items"][: cfg["forward_pe_top_n"]]
    w = {h["code"]: h["weight"] for h in top}

    # 本益比代理 & 河流
    pe = ind.pe_proxy_series(raw.get("per") or {}, w, dates)
    river = ind.pe_river(px["close"], pe)

    # 前瞻本益比
    fwd_items, fwd_vals, trail_vals = [], {}, {}
    for h in top:
        f = (raw.get("fwd") or {}).get(h["code"]) or {}
        per_df = (raw.get("per") or {}).get(h["code"])
        trail = float(per_df["per"].dropna().iloc[-1]) if per_df is not None and not per_df.empty else f.get("trail_pe")
        fwd_vals[h["code"]], trail_vals[h["code"]] = f.get("fwd_pe"), trail
        fwd_items.append({**h, "fwd_pe": f.get("fwd_pe"), "trail_pe": trail, "src": f.get("src", "無")})
    covered = sum(w[c] for c, v in fwd_vals.items() if v)
    fwd = {
        "items": fwd_items,
        "weighted_fwd": ind.weighted_harmonic(fwd_vals, w),
        "weighted_trail": ind.weighted_harmonic(trail_vals, w),
        "coverage": covered,
        "total_weight_top": sum(w.values()),
    }

    # 情緒
    vix_s = _align(dates, raw.get("vix"), "value", ffill=True)
    fg_s = _align(dates, raw.get("fg"), "value")
    vix_pct = ind.rolling_pct(vix_s, 250, 120)

    # 籌碼
    mkt = raw.get("mkt_inst")
    chips5 = pd.Series(np.nan, index=dates.index)
    if mkt is not None and not mkt.empty:
        m = mkt.set_index("date")
        net = (m["foreign"] + m["trust"]).rolling(5).sum()
        chips5 = dates.map(net).astype(float)

    # 訊號
    # 台股恐慌指數
    twf, twf_pct, twf_raw = ind.tw_fear(dates, raw.get("taiex"), raw.get("mm"))

    wait = ind.wait_or_buy(dates, px["close"], px["low"], twf)
    try:
        fflow = ind.foreign_flow(dates, px["close"], px["low"], raw.get("mkt_inst"), raw.get("fut_inst"))
    except Exception as e:  # noqa: BLE001
        print("foreign_flow 失敗：", e)
        fflow = None
    try:
        from fetch import research
        lev2 = research.lev2_backtest(pd.DataFrame({"date": dates.values, "close": px["close"].values, "low": px["low"].values}), raw.get("price"), raw.get("lev2_price"), raw.get("lev2_margin"), raw.get("lev2_hold"))
    except Exception as e:  # noqa: BLE001
        print("lev2 回測失敗：", e)
        lev2 = {"error": str(e)}
    try:
        mvol = research.market_volume_backtest(dates, px["close"], px["low"], px["volume"], raw.get("mkt_turnover"))
    except Exception as e:  # noqa: BLE001
        print("market volume 回測失敗：", e)
        mvol = {"error": str(e)}
    if wait is not None:
        wait["rebound"] = ind.rebound_volume(dates, px["close"], px["low"], px["volume"])

    sig_in = pd.DataFrame({"close": px["close"], "vix": vix_s, "pe": pe, "tw_fear": twf})
    sig = ind.signal(sig_in, cfg["signal_weights"])
    bt = ind.signal_backtest(px["close"], px["low"], dates, sig["score"], 60)
    score_now = sig["score"].iloc[-1]
    cur_bucket = None
    if np.isfinite(score_now):
        cur_bucket = next((r for r in bt["rows"] if r["lo"] <= score_now < r["lo"] + 20 or (r["lo"] == 80 and score_now >= 80)), None)

    # 預測
    fc_cfg = cfg["forecast"]
    fc = ind.forecast(px["close"], fc_cfg["horizon"], fc_cfg["lookback_days"], fc_cfg["paths"], fc_cfg["block"])
    fdates = pd.bdate_range(last["date"] + pd.Timedelta(days=1), periods=fc_cfg["horizon"])
    fc["dates"] = _ds(fdates)

    # 融資成本估算（分割後開始，避免單位問題）
    split_start = max((s["date"] for s in cfg["splits"]), default=cfg["start_date"])
    mcost = ind.margin_cost(dates, px["close"], px["high"], px["low"], raw.get("margin"), split_start)
    cr = raw.get("credit")
    credit = None
    if cr is not None and len(cr):
        cr = cr.sort_values("date")
        lastc = cr.iloc[-1]
        credit = {
            "dates": _ds(cr["date"]),
            "keep_rate": _ser(cr["keep_rate"].astype(float), 2),
            "margin_amt": _ser(cr["margin_amt"].astype(float), 1),
            "last": {k: (lastc[k] if k != "date" else lastc["date"].strftime("%Y-%m-%d")) for k in cr.columns},
        }

    def tail(df, n=260):
        return None if df is None or df.empty else df.sort_values("date").iloc[-n:]

    ei, mi, mg, hd = tail(raw.get("etf_inst")), tail(mkt), tail(raw.get("margin")), raw.get("holders")
    out = {
        "meta": {
            "generated": dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime("%Y-%m-%d %H:%M"),
            "mock": bool(raw.get("mock")),
            "last_date": last["date"].strftime("%Y-%m-%d"),
            "etf": cfg["etf"],
            "intraday_api": cfg.get("intraday_api", ""),
        },
        "quote": {
            "date": last["date"].strftime("%Y-%m-%d"), "open": last["open"], "high": last["high"],
            "low": last["low"], "close": last["close"], "volume": last["volume"],
            "change": last["close"] - prev["close"], "change_pct": (last["close"] / prev["close"] - 1) * 100,
            "vol_ma5": float(px["volume"].iloc[-5:].mean()),
            "hi52": float(px["high"].iloc[-250:].max()), "lo52": float(px["low"].iloc[-250:].min()),
        },
        "dates": _ds(dates),
        "ohlc": {k: _ser(px[k], 2) for k in ("open", "high", "low", "close")} | {"volume": _ser(px["volume"], 0)},
        "ind": {k: _ser(t[k], 3) for k in t.columns},
        "pe": None if river is None else {
            "series": _ser(pe, 2), "band_pe": river["band_pe"], "current": river["current"], "pct": river["pct"],
            "n": river["n"], "bands": {k: _ser(v, 2) for k, v in river["bands"].items()},
            "codes": list(w),
        },
        "fwd": fwd,
        "holdings": {**holdings, "top10_sum": sum(h["weight"] for h in holdings["items"][:10])},
        "sentiment": {
            "vix": _ser(vix_s, 2), "vix_last": vix_s.dropna().iloc[-1] if vix_s.notna().any() else None,
            "vix_pct": vix_pct.dropna().iloc[-1] if vix_pct.notna().any() else None,
            "fg": _ser(fg_s, 1), "fg_last": fg_s.dropna().iloc[-1] if fg_s.notna().any() else None,
            "tw": _ser(twf, 1),
            "tw_last": twf.dropna().iloc[-1] if twf.notna().any() else None,
            "tw_label": ind.fear_label(twf.dropna().iloc[-1] if twf.notna().any() else None),
            "tw_parts": {k: {"pct": twf_pct[k].dropna().iloc[-1] if twf_pct[k].notna().any() else None,
                             "raw": twf_raw[k].dropna().iloc[-1] if twf_raw[k].notna().any() else None}
                         for k in twf_pct.columns},
        },
        "research": {"lev2": lev2, "mvol": mvol},
        "chips": {
            "etf": None if ei is None else {"dates": _ds(ei["date"]), **{k: _ser(ei[k], 0) for k in ("foreign", "trust", "dealer")}},
            "market": None if mi is None else {"dates": _ds(mi["date"]), **{k: _ser(mi[k], 1) for k in ("foreign", "trust", "dealer")}},
            "margin": None if mg is None else {"dates": _ds(mg["date"]), "margin": _ser(mg["margin"], 0), "short": _ser(mg["short"], 0)},
            "margin_cost": mcost,
            "foreign_flow": fflow,
            "credit": credit,
            "lev2_holders": None if raw.get("lev2_hold") is None or raw["lev2_hold"].empty else
                {"dates": _ds(raw["lev2_hold"]["date"]), "people": _ser(raw["lev2_hold"]["people"], 0)},
            "holders": None if hd is None or hd.empty else {"dates": _ds(hd["date"]), "people": _ser(hd["people"], 0)},
        },
        "forecast": fc,
        "wait": wait,
        "signal": {
            "score": score_now, "label": ind.label_for(score_now), "desc": (f"歷史上分數在 {cur_bucket['bucket']} 時，一年後平均 {cur_bucket['fwd1y']:+.0f}%（所有日子 {bt['all']['fwd1y']:+.0f}%）"
                     + ("；短期波動大，常常還會再跌" if score_now >= 80 else "")) if cur_bucket and cur_bucket.get("fwd1y") is not None and bt["all"].get("fwd1y") is not None else "", "weights": cfg["signal_weights"],
            "sub": {k: sig[k].iloc[-1] for k in cfg["signal_weights"]},
            "history": _ser(sig["score"], 1),
            "backtest": bt,
            "current_bucket": cur_bucket,
        },
    }
    return _clean(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "data.json"))
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8"))
    if a.mock:
        from .mock import make_raw
        raw = make_raw(cfg)
    else:
        from .sources import load_all
        raw = load_all(cfg, os.path.join(ROOT, "data"))
    data = build(raw, cfg)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    print(f"wrote {a.out}  last={data['meta']['last_date']}  close={data['quote']['close']}  "
          f"signal={data['signal']['score']} ({data['signal']['label']})")


if __name__ == "__main__":
    main()
