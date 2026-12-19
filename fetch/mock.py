"""模擬資料：欄位與 sources.load_all() 完全相同，只用來測試畫面與計算。數字不是真的。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_raw(cfg: dict, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(cfg["start_date"], "2026-12-16")
    n = len(dates)
    # 調整後價格：17.5 → ~101，年化波動約 18%，用布朗橋固定頭尾
    dW = rng.normal(0, 0.18 / np.sqrt(250), n)
    W = np.cumsum(dW)
    bridge = W - np.linspace(0, 1, n) * W[-1]
    logp = np.linspace(np.log(17.5), np.log(101.0), n) + bridge
    close = np.exp(logp)
    o = close * np.exp(rng.normal(0, 0.004, n))
    hi = np.maximum(o, close) * np.exp(np.abs(rng.normal(0, 0.006, n)))
    lo = np.minimum(o, close) * np.exp(-np.abs(rng.normal(0, 0.006, n)))
    vol = np.exp(rng.normal(np.log(60000), 0.35, n))
    px = pd.DataFrame({"date": dates, "open": o, "high": hi, "low": lo, "close": close, "volume": vol})
    # 模擬「原始未調整」：分割前價格 ×4
    for s in cfg["splits"]:
        m = px["date"] < pd.Timestamp(s["date"])
        px.loc[m, ["open", "high", "low", "close"]] *= s["ratio"]
        px.loc[m, "volume"] /= s["ratio"]

    # VIX：OU + 偶發尖峰
    v = np.empty(n); v[0] = 17
    for i in range(1, n):
        v[i] = v[i-1] + 0.05 * (17 - v[i-1]) + rng.normal(0, 1.0) + (rng.random() < 0.004) * rng.uniform(8, 20)
    v = np.clip(v, 10, 70)
    vix = pd.DataFrame({"date": dates, "value": v})
    fg = pd.DataFrame({"date": dates[-500:], "value": np.clip(100 - (v[-500:] - 10) * 3 + rng.normal(0, 6, 500), 2, 98)})

    # 個股 PE：跟價格動能相關的均值回歸
    mom = pd.Series(np.log(close)).diff(120).fillna(0).to_numpy()
    per = {}
    for h, base in zip(cfg["holdings"]["items"][: cfg["forward_pe_top_n"]], [20, 18, 15, 22, 16]):
        e = rng.normal(0, 0.02, n).cumsum() * 0.3
        per[h["code"]] = pd.DataFrame({"date": dates, "per": base * np.exp(1.2 * mom + e - e.mean())})
    fwd = {h["code"]: {"fwd_pe": f, "trail_pe": None, "src": "模擬"}
           for h, f in zip(cfg["holdings"]["items"][: cfg["forward_pe_top_n"]], [19.5, 17.0, 13.8, 21.0, None])}

    d2 = dates[-520:]
    k = len(d2)
    etf_inst = pd.DataFrame({"date": d2, "foreign": rng.normal(0, 8000, k), "trust": rng.normal(500, 1500, k),
                             "dealer": rng.normal(0, 3000, k)})
    mkt_inst = pd.DataFrame({"date": d2, "foreign": rng.normal(0, 120, k), "trust": rng.normal(10, 30, k),
                             "dealer": rng.normal(0, 40, k)})
    margin = pd.DataFrame({"date": d2, "margin": 40000 + np.cumsum(rng.normal(0, 400, k)),
                           "short": np.abs(3000 + np.cumsum(rng.normal(0, 80, k)))})
    wk = pd.date_range(end="2026-12-11", periods=104, freq="W-FRI")
    holders = pd.DataFrame({"date": wk, "people": (1.2e6 + np.linspace(0, 1.5e6, 104) + rng.normal(0, 2e4, 104)).round()})
    tx_close = close * 600 * np.exp(rng.normal(0, 0.002, n).cumsum() * 0.1)
    taiex = pd.DataFrame({"date": dates, "high": tx_close * 1.005, "low": tx_close * 0.995, "close": tx_close})
    mm = pd.DataFrame({"date": dates, "value": 165 + 10 * np.tanh(pd.Series(np.log(close)).diff(60).fillna(0).to_numpy() * 5) + rng.normal(0, 2, n)})
    cd = pd.bdate_range("2026-08-03", "2026-12-16")
    credit = pd.DataFrame({"date": cd, "keep_rate": 170 + np.cumsum(rng.normal(0, 1.2, len(cd))),
                           "below_acc": rng.integers(100, 600, len(cd)), "call_acc": rng.integers(5, 60, len(cd)),
                           "call_amt": rng.integers(1e6, 5e7, len(cd)), "exe_acc": rng.integers(5, 40, len(cd)),
                           "exe_amt": rng.integers(1e6, 3e7, len(cd)), "margin_amt": 4200 + np.cumsum(rng.normal(0, 15, len(cd)))})
    fd = pd.bdate_range("2018-01-02", "2026-12-16")
    fut = pd.DataFrame({"date": fd, "net": (-30000 + np.cumsum(rng.normal(0, 1500, len(fd)))).round()})
    ld = pd.bdate_range("2016-01-04", "2026-12-16")
    lev2p = pd.DataFrame({"date": ld, "close2": 20 * np.exp(np.cumsum(rng.normal(0.0006, 0.025, len(ld)))),
                          "money": np.exp(rng.normal(21, 0.5, len(ld)))})
    lev2m = pd.DataFrame({"date": ld, "margin": np.abs(20000 + np.cumsum(rng.normal(0, 400, len(ld)))), "short": 0})
    wk = pd.date_range("2016-01-08", "2026-12-11", freq="W-FRI")
    lev2h = pd.DataFrame({"date": wk, "people": np.abs(50000 + np.cumsum(rng.normal(200, 3000, len(wk))))})
    mt = pd.DataFrame({"date": ld, "turnover": np.exp(rng.normal(8.5, 0.3, len(ld)))})
    return {"mock": True, "credit": credit, "fut_inst": fut, "mkt_turnover": mt, "lev2_price": lev2p, "lev2_margin": lev2m, "lev2_hold": lev2h, "taiex": taiex, "mm": mm, "price": px, "etf_inst": etf_inst, "mkt_inst": mkt_inst, "margin": margin,
            "per": per, "fwd": fwd, "vix": vix, "fg": fg, "holders": holders}
