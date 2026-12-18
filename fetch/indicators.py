"""純計算：不碰網路，方便測試。"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------- 價格整理 ----------
def adjust_splits(px: pd.DataFrame, splits: list[dict]) -> pd.DataFrame:
    """把分割前的價格除以 ratio、量乘以 ratio。若資料來源已經調整過（跨分割日沒有斷崖）就不動。"""
    px = px.copy().sort_values("date").reset_index(drop=True)
    for s in splits:
        d, r = pd.Timestamp(s["date"]), float(s["ratio"])
        before, after = px[px["date"] < d], px[px["date"] >= d]
        if before.empty or after.empty:
            continue
        jump = after["close"].iloc[0] / before["close"].iloc[-1]
        if jump < 1.6 / r:  # 有斷崖 → 還沒調整
            m = px["date"] < d
            for c in ("open", "high", "low", "close"):
                px.loc[m, c] = px.loc[m, c] / r
            px.loc[m, "volume"] = px.loc[m, "volume"] * r
    return px


# ---------- 技術指標 ----------
def technicals(px: pd.DataFrame) -> pd.DataFrame:
    c, h, l = px["close"], px["high"], px["low"]
    out = pd.DataFrame(index=px.index)
    for n in (5, 20, 60, 120, 240):
        out[f"ma{n}"] = c.rolling(n).mean()
    sd = c.rolling(20).std(ddof=0)
    out["bb_mid"] = out["ma20"]
    out["bb_up"] = out["ma20"] + 2 * sd
    out["bb_lo"] = out["ma20"] - 2 * sd
    out["pctb"] = (c - out["bb_lo"]) / (out["bb_up"] - out["bb_lo"])
    out["bw"] = (out["bb_up"] - out["bb_lo"]) / out["bb_mid"] * 100
    # RSI(14) Wilder
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    out["rsi"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    # MACD(12,26,9)
    e12, e26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    out["macd"] = e12 - e26
    out["macd_sig"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_sig"]
    # KD(9,3,3)
    lo9, hi9 = l.rolling(9).min(), h.rolling(9).max()
    rsv = (c - lo9) / (hi9 - lo9) * 100
    k = rsv.ewm(alpha=1 / 3, adjust=False).mean()
    out["k"], out["d"] = k, k.ewm(alpha=1 / 3, adjust=False).mean()
    out["bias240"] = (c / out["ma240"] - 1) * 100
    return out


def rolling_pct(s: pd.Series, window: int, min_periods: int) -> pd.Series:
    """每一天在過去 window 天裡的百分位（0–100），只用當天以前的資料。"""
    return s.rolling(window, min_periods=min_periods).apply(
        lambda a: (a[:-1] < a[-1]).mean() * 100 if len(a) > 1 else np.nan, raw=True)


# ---------- 本益比 ----------
def weighted_harmonic(values: dict[str, float], weights: dict[str, float]) -> float | None:
    num = den = 0.0
    for k, v in values.items():
        if v is None or not np.isfinite(v) or v <= 0:
            continue
        num += weights[k]
        den += weights[k] / v
    return num / den if den > 0 else None


def pe_proxy_series(per: dict[str, pd.DataFrame], weights: dict[str, float], dates: pd.Series) -> pd.Series:
    """前 N 大成分股 trailing PE 的加權調和平均，當作 0050 的本益比代理值。"""
    frame = pd.DataFrame({"date": dates})
    for code, df in per.items():
        if df is None or df.empty:
            continue
        s = df.set_index("date")["per"].where(lambda x: x > 0)
        frame[code] = frame["date"].map(s)
    codes = [c for c in frame.columns if c != "date"]
    if not codes:
        return pd.Series(np.nan, index=frame.index)
    frame[codes] = frame[codes].ffill(limit=5)
    w = np.array([weights[c] for c in codes])
    vals = frame[codes].to_numpy(dtype=float)
    ok = np.isfinite(vals) & (vals > 0)
    num = (ok * w).sum(1)
    den = np.where(ok, w / np.where(ok, vals, 1), 0).sum(1)
    res = np.where((den > 0) & (num >= 0.6 * w.sum()), num / np.where(den > 0, den, 1), np.nan)
    return pd.Series(res, index=frame.index)


def pe_river(close: pd.Series, pe: pd.Series, lookback: int = 1250):
    """河流圖：用過去 lookback 天 PE 的 10/25/50/75/90 百分位 × 隱含 EPS。"""
    hist = pe.dropna().iloc[-lookback:]
    if len(hist) < 120:
        return None
    qs = {f"p{int(q*100)}": float(hist.quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)}
    eps = close / pe
    bands = {k: (eps * v) for k, v in qs.items()}
    cur = pe.dropna().iloc[-1]
    pct = float((hist < cur).mean() * 100)
    return {"band_pe": qs, "bands": bands, "current": float(cur), "pct": pct, "n": int(len(hist))}


# ---------- 走勢預測 ----------
def forecast(close: pd.Series, horizon=20, lookback=750, paths=4000, block=5, seed=7):
    lr = np.log(close).diff().dropna().to_numpy()
    hist = lr[-lookback:]
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(horizon / block))
    starts = rng.integers(0, len(hist) - block, size=(paths, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(paths, -1)[:, :horizon]
    cum = np.cumsum(hist[idx], axis=1)
    last = float(close.iloc[-1])
    q = {f"q{p}": (last * np.exp(np.percentile(cum, p, axis=0))).tolist() for p in (10, 25, 50, 75, 90)}
    p_up = float((cum[:, -1] > 0).mean())

    # 回測：過去每一天用「當時以前」的 20 日報酬分布估 80% 區間，看實際落點
    c = close.to_numpy()
    fwd = np.log(c[horizon:] / c[:-horizon])  # fwd[i] = t=i 起算的未來報酬
    cover = hits = n = nd = 0
    preds = []
    for t in range(lookback + horizon, len(c) - horizon):
        past = fwd[t - lookback: t - horizon]  # 這些報酬在 t 時都已實現
        lo, hi = np.percentile(past, [10, 90])
        pu = (past > 0).mean()
        actual = fwd[t]
        cover += lo <= actual <= hi
        if pu != 0.5:
            hits += (pu > 0.5) == (actual > 0)
            nd += 1
        preds.append(pu)
        n += 1
    base_up = float((fwd > 0).mean())
    return {
        "horizon": horizon, "last_close": last, **q, "p_up": p_up,
        "coverage": cover / n if n else None, "hit_rate": hits / nd if nd else None,
        "n_eval": n, "base_up": base_up,
    }


# ---------- 台股恐慌指數（仿 ToAlpha 公開的方法） ----------
def tw_fear(dates: pd.Series, tx: pd.DataFrame | None, mm: pd.DataFrame | None, window=1250, minp=250):
    """每個指標跟過去 5 年比百分位（方向統一成越高越恐慌），取平均；至少要 2 個指標。
    指標：加權指數 20 日年化波動率、距一年高點跌幅、大盤融資維持率（越低越恐慌）。"""
    comp = pd.DataFrame(index=dates.index)
    if tx is not None and not tx.empty:
        t = tx.drop_duplicates("date").set_index("date").sort_index()
        lr = np.log(t["close"]).diff()
        vol = lr.rolling(20).std() * np.sqrt(250) * 100
        dd = (t["close"] / t["high"].rolling(250, min_periods=60).max() - 1) * 100
        comp["vol"] = dates.map(vol).astype(float)
        comp["dd"] = dates.map(dd).astype(float)
    if mm is not None and not mm.empty:
        m = mm.drop_duplicates("date").set_index("date")["value"].sort_index()
        comp["mm"] = dates.map(m.reindex(m.index.union(dates)).ffill(limit=5)).astype(float)
    raw = comp.copy()
    pct = pd.DataFrame(index=dates.index)
    if "vol" in comp: pct["vol"] = rolling_pct(comp["vol"], window, minp)
    if "dd" in comp: pct["dd"] = 100 - rolling_pct(comp["dd"], window, minp)     # 跌越深越恐慌
    if "mm" in comp: pct["mm"] = 100 - rolling_pct(comp["mm"], window, minp)     # 維持率越低越恐慌
    n_ok = pct.notna().sum(1)
    score = pct.mean(1).where(n_ok >= 2)
    return score, pct, raw


def fear_label(v):
    if v is None or not np.isfinite(v):
        return "資料不足"
    return "極度恐慌" if v >= 80 else "恐慌" if v >= 60 else "中性" if v >= 40 else "樂觀" if v >= 20 else "極度樂觀"


# ---------- 進場環境指數（長期持有） ----------
def signal(df: pd.DataFrame, weights: dict) -> pd.DataFrame:
    """用 0050 十年資料校準：恐慌與評價最能幫長期投資人買到相對低成本；技術超賣、跌深單獨看沒有幫助。
    panic   = 美股 VIX 的 5 年百分位、台股恐慌指數（缺時改用 0050 自身 20 日波動率百分位）的平均
    valuation = 100 − 本益比 5 年百分位
    df 需含 close, vix, pe, tw_fear(可缺)。"""
    s = pd.DataFrame(index=df.index)
    vix_p = rolling_pct(df["vix"], 1250, 250)
    vol20 = np.log(df["close"]).diff().rolling(20).std() * np.sqrt(250)
    tw = df["tw_fear"] if "tw_fear" in df else pd.Series(np.nan, index=df.index)
    tw = tw.where(tw.notna(), rolling_pct(vol20, 1250, 250))
    s["panic"] = pd.concat([vix_p, tw], axis=1).mean(1)
    s["valuation"] = 100 - rolling_pct(df["pe"], 1250, 250)
    keys = list(weights)
    W = np.array([weights[k] for k in keys])
    V = s.reindex(columns=keys).to_numpy(dtype=float)
    ok = np.isfinite(V)
    wsum = (ok * W).sum(1)
    s["score"] = np.where(wsum >= 0.6, np.nansum(np.where(ok, V, 0) * W, 1) / np.where(wsum > 0, wsum, 1), np.nan)
    return s


def signal_backtest(close: pd.Series, low: pd.Series, dates: pd.Series, score: pd.Series, horizon=60, long_h=250):
    """1) 依分數分組：一年後報酬、60 天內再跌 3% 以上的機率、當天 vs 接下來 3 個月均價。
    2) 公平比較：每週存入 1 單位現金，「≥60 扣 2 倍、<40 扣 0.5 倍」（從現金池扣，沒扣的錢留著）
       vs 每週固定扣 1 單位；期末持股市值＋剩餘現金。"""
    c = close.to_numpy(dtype=float); lw = low.to_numpy(dtype=float); n = len(c)
    sc = score.to_numpy(dtype=float)
    edge = np.full(n, np.nan); low3 = np.full(n, np.nan)
    cs = np.concatenate([[0], np.cumsum(c)])
    for t in range(n - horizon):
        edge[t] = (cs[t + horizon + 1] - cs[t + 1]) / horizon / c[t] - 1
        low3[t] = float(lw[t + 1:t + horizon + 1].min() < c[t] * 0.97)
    fwd1y = np.r_[c[long_h:] / c[:-long_h] - 1, np.full(long_h, np.nan)]
    d = pd.DataFrame({"score": sc, "edge": edge, "low3": low3, "fwd1y": fwd1y}).dropna(subset=["score", "edge"])
    def stats(m):
        return {"n": int(len(m)),
                "edge": float(m["edge"].mean() * 100) if len(m) else None,
                "p_low3": float(m["low3"].mean() * 100) if len(m) else None,
                "fwd1y": float(m["fwd1y"].dropna().mean() * 100) if m["fwd1y"].notna().any() else None}
    rows = []
    for lo in range(0, 100, 20):
        hi = lo + 20
        m = d[(d["score"] >= lo) & ((d["score"] < hi) if hi < 100 else (d["score"] <= 100))]
        rows.append({"bucket": f"{lo}–{hi}", "lo": lo, **stats(m)})

    def sim(t0, t1):
        pool = sh = fsh = 0.0
        for t in range(t0, t1, 5):
            if not np.isfinite(sc[t]):
                continue
            pool += 1
            want = 2.0 if sc[t] >= 60 else 0.5 if sc[t] < 40 else 1.0
            spend = min(pool, want); pool -= spend
            sh += spend / c[t]; fsh += 1 / c[t]
        return (sh * c[t1] + pool) / (fsh * c[t1]) - 1 if fsh else None
    first = int(np.argmax(np.isfinite(sc))) if np.isfinite(sc).any() else None
    fair = None
    if first is not None and n - first > 800:
        full = sim(first, n - 1)
        wins = [sim(t0, t0 + 750) for t0 in range(first, n - 750, 63)]
        wins = [w for w in wins if w is not None]
        fair = {"full": full * 100, "roll_mean": float(np.mean(wins) * 100), "roll_win": float(np.mean([w > 0 for w in wins]) * 100),
                "roll_n": len(wins), "years": round((n - 1 - first) / 250, 1)}
    return {"horizon": horizon, "long_h": long_h, "rows": rows, "all": stats(d), "fair": fair}


def wait_or_buy(dates: pd.Series, close: pd.Series, low: pd.Series, fear: pd.Series,
                horizons=(5, 10, 20), levels=(1, 2, 3, 5, 8), min_n=30):
    """今天買 vs 再等幾天：從歷史挑出「恐慌程度 + 當天漲跌」跟今天相似的日子，統計之後的走勢。"""
    c = close.to_numpy(float); l = low.to_numpy(float); n = len(c)
    ret = np.r_[np.nan, c[1:] / c[:-1] - 1]
    fz = fear.to_numpy(float)
    fb = lambda v: None if not np.isfinite(v) else min(4, int(v // 20))            # noqa: E731
    rb = lambda r: None if not np.isfinite(r) else (0 if r <= -0.03 else 1 if r <= -0.01 else 2 if r < 0.01 else 3 if r < 0.03 else 4)  # noqa: E731
    fnames = ["極度樂觀", "樂觀", "中性", "恐慌", "極度恐慌"]
    rnames = ["大跌 3% 以上", "跌 1–3%", "平盤附近", "漲 1–3%", "大漲 3% 以上"]
    T = n - 1
    f0, r0 = fb(fz[T]), rb(ret[T])
    hmax = max(horizons)
    cand = np.arange(1, n - 1)

    def pick(use_r):
        m = np.array([fb(fz[t]) == f0 and (not use_r or rb(ret[t]) == r0) for t in cand]) if f0 is not None else np.zeros(len(cand), bool)
        return cand[m]
    sel, label = pick(True), f"台股恐慌「{fnames[f0]}」且當天{rnames[r0]}" if f0 is not None and r0 is not None else "資料不足"
    if len(sel[sel < n - hmax]) < min_n and f0 is not None:
        sel, label = pick(False), f"台股恐慌「{fnames[f0]}」"

    def stats(idx):
        rows = []
        for h in horizons:
            ii = idx[idx < n - h]
            if len(ii) == 0:
                rows.append({"h": h, "n": 0}); continue
            mins = np.array([l[t + 1:t + h + 1].min() / c[t] - 1 for t in ii])
            end = np.array([c[t + h] / c[t] - 1 for t in ii])
            rows.append({"h": h, "n": int(len(ii)),
                         "p_any": float((mins < 0).mean() * 100), "p2": float((mins < -0.02).mean() * 100),
                         "p5": float((mins < -0.05).mean() * 100), "med_low": float(np.median(mins) * 100),
                         "p_higher": float((end > 0).mean() * 100), "avg_wait": float(end.mean() * 100)})
        return rows
    lv = []
    ii = sel[sel < n - 10]
    for pct in levels:
        row = {"pct": pct, "price": float(c[T] * (1 - pct / 100))}
        for h in horizons:
            jj = sel[sel < n - h]
            row[f"fill{h}"] = float(np.mean([l[t + 1:t + h + 1].min() <= c[t] * (1 - pct / 100) for t in jj]) * 100) if len(jj) else None
        lv.append(row)
    sim = []
    last_t = None
    for t in sel[::-1]:
        if t >= T - 2: continue
        if last_t is not None and last_t - t < 5: continue
        last_t = t
        h = min(20, n - 1 - t)
        if h < 1: continue
        mn = l[t + 1:t + h + 1].min() / c[t] - 1
        sim.append({"date": pd.Timestamp(dates.iloc[t]).strftime("%Y-%m-%d"), "ret": float(ret[t] * 100), "fear": float(fz[t]),
                    "min20": float(mn * 100), "r20": float((c[t + 20] / c[t] - 1) * 100) if t + 20 < n else None})
        if len(sim) >= 8: break
    return {"date": pd.Timestamp(dates.iloc[T]).strftime("%Y-%m-%d"), "close": float(c[T]), "ret": float(ret[T] * 100),
            "fear": float(fz[T]) if np.isfinite(fz[T]) else None, "label": label, "n": int(len(sel[sel < n - hmax])),
            "rows": stats(sel), "base": stats(cand), "levels": lv, "similar": sim}


def label_for(score: float | None) -> str:
    if score is None or not np.isfinite(score):
        return "資料不足"
    return ("極度恐慌" if score >= 80 else "恐慌" if score >= 60 else
            "中性" if score >= 40 else "偏樂觀" if score >= 20 else "過熱")



# ---------- 融資成本估算 ----------
def margin_cost(dates: pd.Series, close: pd.Series, high: pd.Series, low: pd.Series,
                margin: pd.DataFrame | None, start: str, loan_ratio: float = 0.6,
                call_ratio: float = 1.2) -> dict | None:
    """估計 0050 融資的平均成本和追繳線。

    方法：從 start（分割後）開始，把融資餘額當成一層層的買進。
    餘額增加 → 新增一層，成本用當天均價 (H+L+C)/3；
    餘額減少 → 每一層按比例減少（不知道是誰還款）。
    追繳價 = 成本 × 融資成數 × 維持率門檻（0.6 × 1.2 = 成本的 72%）。
    """
    if margin is None or margin.empty:
        return None
    s = pd.Timestamp(start)
    px = pd.DataFrame({"date": pd.to_datetime(dates), "tp": (high + low + close) / 3, "close": close})
    mg = margin.drop_duplicates("date").copy()
    mg["date"] = pd.to_datetime(mg["date"])
    df = px.merge(mg[["date", "margin"]], on="date", how="inner")
    df = df[(df["date"] >= s) & df["margin"].notna() & df["tp"].notna()].reset_index(drop=True)
    if len(df) < 20:
        return None
    k = loan_ratio * call_ratio
    lp, lq = [float(df["tp"].iloc[0])], [float(df["margin"].iloc[0])]
    avg = []
    for i in range(len(df)):
        b, p = float(df["margin"].iloc[i]), float(df["tp"].iloc[i])
        tot = sum(lq)
        if i > 0:
            if b > tot:
                lp.append(p)
                lq.append(b - tot)
            elif b < tot and tot > 0:
                f = b / tot
                lq = [q * f for q in lq]
        tot = sum(lq)
        avg.append(sum(p_ * q for p_, q in zip(lp, lq)) / tot if tot > 0 else np.nan)
    df["avg"] = avg
    tot = sum(lq)
    c = float(df["close"].iloc[-1])
    ac = float(df["avg"].iloc[-1])
    lp_a, lq_a = np.array(lp), np.array(lq)
    under_water = float(lq_a[lp_a > c].sum() / tot * 100) if tot > 0 else None
    # 每一層的追繳價 ≥ 今天收盤 → 這部分估計已低於門檻
    in_call = float(lq_a[lp_a * k >= c].sum() / tot * 100) if tot > 0 else None
    # 再跌多少，會有 10% / 25% 的融資部位碰到追繳線
    order = np.argsort(-lp_a)
    cum = np.cumsum(lq_a[order]) / tot if tot > 0 else np.array([])
    def drop_for(share):
        if not len(cum):
            return None
        j = int(np.searchsorted(cum, share))
        j = min(j, len(order) - 1)
        line = lp_a[order][j] * k
        return (line / c - 1) * 100
    return {
        "start": s.strftime("%Y-%m-%d"),
        "dates": [d.strftime("%Y-%m-%d") for d in df["date"]],
        "avg": [round(float(x), 2) for x in df["avg"]],
        "avg_cost": ac,
        "est_call": ac * k,
        "close": c,
        "dist_avg": (c / ac - 1) * 100,
        "dist_call": (ac * k / c - 1) * 100,
        "under_water": under_water,
        "in_call": in_call,
        "drop_10": drop_for(0.10),
        "drop_25": drop_for(0.25),
        "balance": float(df["margin"].iloc[-1]),
        "k": k,
    }


# ---------- 跌深反彈的量能 ----------
def rebound_volume(dates: pd.Series, close: pd.Series, low: pd.Series, volume: pd.Series,
                   dd_th: float = -0.10, up_th: float = 0.02, look: int = 5) -> dict:
    """跌深後的大漲日（距一年高點 < -10%、單日 > +2%），依量比（當天量 / 前 20 日均量）分三組，
    統計之後 20 / 60 / 120 天的表現。並找出最近 look 天內有沒有這種日子。"""
    c, l, v = close.reset_index(drop=True), low.reset_index(drop=True), volume.reset_index(drop=True)
    r = c.pct_change()
    dd = c / c.rolling(250, min_periods=120).max() - 1
    vr = v / v.rolling(20).mean().shift(1)
    ev = (r > up_th) & (dd < dd_th) & vr.notna()
    idx = np.where(ev.to_numpy())[0]
    if len(idx) < 9:
        return {"active": False}
    q1, q2 = np.quantile(vr.iloc[idx], [1 / 3, 2 / 3])
    lowmin20 = l[::-1].rolling(20, min_periods=20).min()[::-1].shift(-1) / c - 1

    def grp(x):
        return "量縮" if x <= q1 else ("放量" if x > q2 else "普通")

    stats = {}
    for g in ("量縮", "普通", "放量"):
        ii = [i for i in idx if grp(vr.iloc[i]) == g]
        ep, last = [], -10**9
        for i in ii:
            if i - last >= 20:
                ep.append(i)
                last = i
        s = {"n_days": len(ii), "n_ep": len(ep)}
        for h in (20, 60, 120):
            f = (c.shift(-h) / c - 1).iloc[ii].dropna()
            s[f"ret{h}"] = float(f.mean() * 100) if len(f) else None
        lm = lowmin20.iloc[ii].dropna()
        s["p_drop5_20"] = float((lm < -0.05).mean() * 100) if len(lm) else None
        stats[g] = s
    n = len(c)
    recent = [i for i in idx if i >= n - look]
    out = {"active": bool(recent), "q1": float(q1), "q2": float(q2), "stats": stats,
           "dd_th": dd_th * 100, "up_th": up_th * 100}
    if recent:
        i = recent[-1]
        out.update({"date": pd.Timestamp(dates.iloc[i]).strftime("%Y-%m-%d"), "ret": float(r.iloc[i] * 100),
                    "vr": float(vr.iloc[i]), "dd": float(dd.iloc[i] * 100), "group": grp(vr.iloc[i])})
    else:
        out["dd"] = float(dd.iloc[-1] * 100) if np.isfinite(dd.iloc[-1]) else None
    return out


# ---------- 外資現貨＋台指期部位 ----------
def foreign_flow(dates: pd.Series, close: pd.Series, low: pd.Series,
                 mkt: pd.DataFrame | None, fut: pd.DataFrame | None) -> dict | None:
    """回測外資籌碼對 0050 之後表現的影響。
    net_pct：外資台指期淨部位在近 250 日的百分位（越低＝空單越多）
    d5：淨部位 5 日變化（>0＝回補空單 / 加多）
    spot5：外資現貨 5 日累計買賣超（億元）"""
    if fut is None or fut.empty or mkt is None or mkt.empty:
        return None
    px = pd.DataFrame({"date": pd.to_datetime(dates).values, "c": close.values, "l": low.values})
    f = fut.drop_duplicates("date")[["date", "net"]].copy()
    m = mkt.drop_duplicates("date")[["date", "foreign"]].copy()
    df = px.merge(f, on="date", how="left").merge(m, on="date", how="left")
    df = df[df["date"] >= f["date"].min()].reset_index(drop=True)
    df["net"] = df["net"].ffill()
    df["foreign"] = df["foreign"].fillna(0)
    c, l = df["c"], df["l"]
    net_pct = df["net"].rolling(250, min_periods=120).rank(pct=True) * 100
    d5 = df["net"] - df["net"].shift(5)
    spot5 = df["foreign"].rolling(5).sum()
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
            o[f"ret{h}"] = float(x.mean() * 100) if len(x) else None
            o[f"up{h}"] = float((x > 0).mean() * 100) if len(x) else None
        x = lm20.iloc[idx].dropna()
        o["p_drop5_20"] = float((x < -0.05).mean() * 100) if len(x) else None
        return o

    valid = net_pct.notna() & d5.notna() & spot5.notna()
    rows = {"所有日子": summ(valid)}
    for lo_, hi_, name in ((0, 20, "空單最多(近一年最低20%)"), (20, 50, "偏空"), (50, 80, "偏多"), (80, 101, "淨部位最高20%")):
        rows[name] = summ(valid & (net_pct > lo_) & (net_pct <= hi_) if lo_ else valid & (net_pct <= hi_))
    states = {
        "現貨買＋期貨回補": (spot5 > 0) & (d5 > 0),
        "現貨買＋期貨加空": (spot5 > 0) & (d5 < 0),
        "現貨賣＋期貨回補": (spot5 < 0) & (d5 > 0),
        "現貨賣＋期貨加空": (spot5 < 0) & (d5 < 0),
    }
    st_rows = {k: summ(valid & v) for k, v in states.items()}
    # 空單最多時，外資開始兩邊都轉向
    st_rows["空單最多20%＋現貨買＋期貨回補"] = summ(valid & (net_pct <= 20) & states["現貨買＋期貨回補"])
    st_rows["空單最多20%＋現貨賣＋期貨加空"] = summ(valid & (net_pct <= 20) & states["現貨賣＋期貨加空"])
    cur_state = next((k for k, v in states.items() if bool(v.iloc[-1])), None)
    return {
        "start": df["date"].iloc[0].strftime("%Y-%m-%d"),
        "level": rows, "state": st_rows,
        "current": {"date": df["date"].iloc[-1].strftime("%Y-%m-%d"), "net": float(df["net"].iloc[-1]),
                    "net_pct": float(net_pct.iloc[-1]) if pd.notna(net_pct.iloc[-1]) else None,
                    "d5": float(d5.iloc[-1]) if pd.notna(d5.iloc[-1]) else None,
                    "spot5": float(spot5.iloc[-1]), "state": cur_state},
        "net_hist": {"dates": [d.strftime("%Y-%m-%d") for d in df["date"].iloc[-260:]],
                     "net": [None if pd.isna(x) else int(x) for x in df["net"].iloc[-260:]]},
    }
