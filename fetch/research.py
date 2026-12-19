"""研究用回測：正 2（00631L）的籌碼對 0050 之後表現有沒有預測力。
結果放進 data.json 的 research.lev2，先看結果再決定要不要上網站。"""
import numpy as np
import pandas as pd


def _summ_factory(c: pd.Series, l: pd.Series):
    fwd = {h: c.shift(-h) / c - 1 for h in (20, 60, 120)}
    lm20 = l[::-1].rolling(20, min_periods=20).min()[::-1].shift(-1) / c - 1

    def summ(mask):
        idx = np.where(mask.fillna(False).to_numpy())[0]
        ep, last = [], -10**9
        for i in idx:
            if i - last >= 20:
                ep.append(i)
                last = i
        o = {"n_days": int(len(idx)), "n_ep": len(ep)}
        for h in (20, 60, 120):
            x = fwd[h].iloc[idx].dropna()
            o[f"ret{h}"] = round(float(x.mean() * 100), 2) if len(x) else None
        x = lm20.iloc[idx].dropna()
        o["p_drop5_20"] = round(float((x < -0.05).mean() * 100), 1) if len(x) else None
        return o
    return summ


def lev2_backtest(px: pd.DataFrame, raw0050: pd.DataFrame | None, lp: pd.DataFrame | None,
                  lm: pd.DataFrame | None, lh: pd.DataFrame | None) -> dict:
    """px：0050（分割調整後）date/close/low；raw0050：0050 未調整行情（算成交金額）；
    lp：00631L 行情（含 money）；lm：00631L 融資（張）；lh：00631L 每週持有人數。"""
    out = {"info": {}}
    df = pd.DataFrame({"date": pd.to_datetime(px["date"]).values, "c": px["close"].values, "l": px["low"].values})
    if raw0050 is not None and len(raw0050):
        m0 = pd.DataFrame({"date": pd.to_datetime(raw0050["date"]),
                           "money0": raw0050["volume"] * 1000 * raw0050["close"]})
        df = df.merge(m0, on="date", how="left")
    if lp is not None and len(lp):
        df = df.merge(lp[["date", "money", "close2"]].assign(date=lambda x: pd.to_datetime(x["date"])), on="date", how="left")
        out["info"]["lev2_price_from"] = str(pd.to_datetime(lp["date"]).min().date())
    if lm is not None and len(lm):
        df = df.merge(lm[["date", "margin"]].rename(columns={"margin": "m2"}).assign(date=lambda x: pd.to_datetime(x["date"])), on="date", how="left")
        out["info"]["lev2_margin_from"] = str(pd.to_datetime(lm["date"]).min().date())
    if lh is not None and len(lh):
        h = lh[["date", "people"]].copy()
        h["date"] = pd.to_datetime(h["date"])
        df = pd.merge_asof(df.sort_values("date"), h.sort_values("date"), on="date", direction="backward")
        out["info"]["lev2_holders_from"] = str(h["date"].min().date())
        out["info"]["lev2_holders_weeks"] = int(len(h))
    if "money" not in df:
        out["error"] = "沒有正 2 行情"
        return out
    df = df[df["money"].notna()].reset_index(drop=True)
    c, l = df["c"], df["l"]
    summ = _summ_factory(c, l)
    dd = c / c.rolling(250, min_periods=120).max() - 1
    base = dd.notna()
    out["all"] = summ(base)
    out["drawdown_all"] = summ(base & (dd < -0.10))

    # A. 正 2 成交熱度：近 20 日正 2 成交金額 / 0050 成交金額，在近一年的百分位
    heat = df["money"].rolling(20).mean() / df["money0"].rolling(20).mean()
    hp = heat.rolling(250, min_periods=120).rank(pct=True) * 100
    out["heat"] = {f"{a}-{b}": summ(base & (hp > a) & (hp <= b)) for a, b in ((0, 20), (20, 50), (50, 80), (80, 100))}

    cur = {"date": df["date"].iloc[-1].strftime("%Y-%m-%d"), "dd": float(dd.iloc[-1] * 100),
           "heat": float(heat.iloc[-1]), "heat_pct": float(hp.iloc[-1]) if pd.notna(hp.iloc[-1]) else None}

    # B. 正 2 融資金額（張 × 價格，避免分割影響）
    if "m2" in df:
        mval = df["m2"].ffill() * 1000 * df["close2"]
        mp = mval.rolling(250, min_periods=120).rank(pct=True) * 100
        ch20 = mval / mval.shift(20) - 1
        out["margin_level"] = {f"{a}-{b}": summ(base & (mp > a) & (mp <= b)) for a, b in ((0, 20), (20, 50), (50, 80), (80, 100))}
        out["dd_margin"] = {
            "跌深＋正2融資20日增>10%": summ(base & (dd < -0.10) & (ch20 > 0.10)),
            "跌深＋正2融資持平": summ(base & (dd < -0.10) & (ch20.abs() <= 0.10)),
            "跌深＋正2融資20日減>10%": summ(base & (dd < -0.10) & (ch20 < -0.10)),
        }
        tail = df["date"].iloc[-260:]
        out["hist"] = {"dates": [d.strftime("%Y-%m-%d") for d in tail],
                       "mval": [None if pd.isna(x) else round(float(x) / 1e8, 2) for x in mval.iloc[-260:]],
                       "pct": [None if pd.isna(x) else round(float(x), 1) for x in mp.iloc[-260:]]}
        cur.update({"m2_val_e": float(mval.iloc[-1] / 1e8), "m2_pct": float(mp.iloc[-1]) if pd.notna(mp.iloc[-1]) else None,
                    "m2_ch20": float(ch20.iloc[-1] * 100) if pd.notna(ch20.iloc[-1]) else None})
    # C. 持有人數 4 週變化（跌深時）
    if "people" in df:
        p = df["people"]
        pch = p / p.shift(20) - 1
        valid = base & pch.notna()
        out["dd_holders"] = {
            "跌深＋持有人數4週增>5%": summ(valid & (dd < -0.10) & (pch > 0.05)),
            "跌深＋持有人數持平": summ(valid & (dd < -0.10) & (pch.abs() <= 0.05)),
            "跌深＋持有人數4週減": summ(valid & (dd < -0.10) & (pch < -0.0)),
        }
        out["holders_all"] = summ(valid)
        cur.update({"people": float(p.iloc[-1]) if pd.notna(p.iloc[-1]) else None,
                    "people_ch20": float(pch.iloc[-1] * 100) if pd.notna(pch.iloc[-1]) else None})
    out["current"] = cur
    return out


def rebalance_days(dates: pd.Series) -> pd.Series:
    """指數調整日：富時（3/6/9/12 月第三個星期五）、MSCI（2/5/8/11 月最後一個交易日）。"""
    d = pd.to_datetime(dates)
    s = pd.Series(False, index=dates.index)
    for (y, m), g in d.groupby([d.dt.year, d.dt.month]):
        if m in (3, 6, 9, 12):
            f = pd.Timestamp(y, m, 1)
            third = f + pd.Timedelta(days=(4 - f.weekday()) % 7 + 14)
            c = g[g >= third]
            if len(c):
                s.loc[c.index[0]] = True
        if m in (2, 5, 8, 11):
            s.loc[g.index[-1]] = True
    return s


def market_volume_backtest(dates, close, low, vol0050, turnover) -> dict:
    """跌深後大漲日，分別用「大盤成交金額」和「0050 成交量」的量比分組，比較之後表現。
    指數調整日不算事件，也不算進 20 日平均。"""
    if turnover is None or len(turnover) == 0:
        return {"error": "沒有大盤成交資料"}
    df = pd.DataFrame({"date": pd.to_datetime(dates).values, "c": close.values, "l": low.values, "v": vol0050.values})
    t = turnover.copy()
    t["date"] = pd.to_datetime(t["date"])
    df = df.merge(t, on="date", how="left")
    df = df[df["turnover"].notna()].reset_index(drop=True)
    c, l = df["c"], df["l"]
    summ = _summ_factory(c, l)
    reb = rebalance_days(df["date"])
    r = c.pct_change()
    dd = c / c.rolling(250, min_periods=120).max() - 1
    tv = df["turnover"].where(~reb)
    vv = df["v"].where(~reb)
    vr_m = df["turnover"] / tv.rolling(20, min_periods=15).mean().shift(1)
    vr_e = df["v"] / vv.rolling(20, min_periods=15).mean().shift(1)
    ev = (r > 0.02) & (dd < -0.10) & ~reb & vr_m.notna() & vr_e.notna()
    out = {"n_events": int(ev.sum()), "rebalance_days": int(reb.sum()), "all": summ(dd.notna()), "event_all": summ(ev)}
    for name, vr in (("market", vr_m), ("etf", vr_e)):
        q1, q2 = vr[ev].quantile([1 / 3, 2 / 3])
        out[name] = {"q1": float(q1), "q2": float(q2),
                     "量縮": summ(ev & (vr <= q1)), "普通": summ(ev & (vr > q1) & (vr <= q2)), "放量": summ(ev & (vr > q2))}
    # 3 日版本
    r3 = c / c.shift(3) - 1
    m3 = df["turnover"].rolling(3).mean() / tv.rolling(20, min_periods=15).mean().shift(3)
    e3 = df["v"].rolling(3).mean() / vv.rolling(20, min_periods=15).mean().shift(3)
    reb3 = reb.rolling(3).max().astype(bool)
    ev3 = (r3 > 0.05) & (dd.shift(3) < -0.10) & ~reb3 & m3.notna() & e3.notna()
    out["n_events3"] = int(ev3.sum())
    for name, vr in (("market3", m3), ("etf3", e3)):
        q1, q2 = vr[ev3].quantile([1 / 3, 2 / 3])
        out[name] = {"q1": float(q1), "q2": float(q2), "量縮": summ(ev3 & (vr <= q1)), "放量": summ(ev3 & (vr > q2))}
    i = len(df) - 1
    out["current"] = {"date": df["date"].iloc[i].strftime("%Y-%m-%d"), "turnover": float(df["turnover"].iloc[i]),
                      "vr_market": float(vr_m.iloc[i]), "vr_etf": float(vr_e.iloc[i]), "rebalance_day": bool(reb.iloc[i]),
                      "r": float(r.iloc[i] * 100), "dd": float(dd.iloc[i] * 100)}
    return out
