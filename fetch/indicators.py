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


# ---------- 買進訊號（長期持有：現在是不是相對低點？） ----------
def signal(df: pd.DataFrame, weights: dict) -> pd.DataFrame:
    """每個子分數 0–100，越高代表「現在越可能是近期相對低點、之後不太會買到更低」。
    df 需含 close, low, high, ma5, ma60, ma240, pctb, rsi, pe, vix, fg(可缺), chips5(可缺)。"""
    s = pd.DataFrame(index=df.index)
    # 回檔深度：距離一年高點跌了多少，跟歷史比的百分位（跌越深分數越高）
    dd = df["close"] / df["high"].rolling(250, min_periods=60).max() - 1
    s["pullback"] = 100 - rolling_pct(dd, 1250, 250)
    # 技術超賣：布林位置、RSI、季線乖離
    bb = (1 - df["pctb"].clip(0, 1)) * 100
    rs = ((70 - df["rsi"]) / 40).clip(0, 1) * 100
    b60 = 100 - rolling_pct(df["close"] / df["ma60"] - 1, 1250, 250)
    s["oversold"] = (bb + rs + b60) / 3
    # 恐慌：VIX 越高、Fear & Greed 越低 → 分數越高（恐慌時通常接近低點）
    vix_pct = rolling_pct(df["vix"], 250, 120)
    if "fg" in df and df["fg"].notna().any():
        s["panic"] = np.where(df["fg"].notna(), 0.5 * vix_pct + 0.5 * (100 - df["fg"]), vix_pct)
    else:
        s["panic"] = vix_pct
    # 評價：本益比在歷史越低越高分
    s["valuation"] = 100 - rolling_pct(df["pe"], 1250, 250)
    # 止跌跡象：避免接刀。站回 5 日線、RSI 比 3 天前高、KD 不再下彎，各 1/3
    st = ((df["close"] > df["ma5"]).astype(float) + (df["rsi"].diff(3) > 0).astype(float)
          + (df["ma5"].diff(2) > 0).astype(float)) / 3 * 100
    s["stabilize"] = st.where(df["ma5"].notna())
    # 籌碼：外資＋投信近 5 日買超的百分位
    s["chips"] = rolling_pct(df["chips5"], 250, 120) if "chips5" in df else np.nan

    keys = list(weights)
    W = np.array([weights[k] for k in keys])
    V = s.reindex(columns=keys).to_numpy(dtype=float)
    ok = np.isfinite(V)
    wsum = (ok * W).sum(1)
    score = np.where(wsum >= 0.6, np.nansum(np.where(ok, V, 0) * W, 1) / np.where(wsum > 0, wsum, 1), np.nan)
    s["score"] = score
    return s


def signal_backtest(close: pd.Series, low: pd.Series, score: pd.Series, horizon=60, drop=0.03, long_h=250):
    """依分數分組，看買進後：未來 horizon 日內還會不會出現更低價、低多少，以及一年後報酬。"""
    fut_low = low[::-1].rolling(horizon, min_periods=horizon).min()[::-1].shift(-1)
    disc = fut_low / close - 1                       # 之後 60 日內最低還會再低多少（負值）
    fwd1y = close.shift(-long_h) / close - 1
    d = pd.DataFrame({"score": score, "disc": disc, "fwd1y": fwd1y}).dropna(subset=["score", "disc"])
    def stats(m):
        return {"n": int(len(m)),
                "p_lower": float((m["disc"] < -drop).mean() * 100) if len(m) else None,
                "avg_disc": float(m["disc"].mean() * 100) if len(m) else None,
                "fwd1y": float(m["fwd1y"].dropna().mean() * 100) if m["fwd1y"].notna().any() else None}
    rows = []
    for lo in range(0, 100, 20):
        hi = lo + 20
        m = d[(d["score"] >= lo) & ((d["score"] < hi) if hi < 100 else (d["score"] <= 100))]
        rows.append({"bucket": f"{lo}–{hi}", "lo": lo, **stats(m)})
    return {"horizon": horizon, "drop": drop * 100, "long_h": long_h, "rows": rows, "all": stats(d)}


def label_for(score: float | None) -> str:
    if score is None or not np.isfinite(score):
        return "資料不足"
    return ("相對低點，可加碼" if score >= 80 else "偏低，可分批買" if score >= 60 else
            "中性，照常扣款" if score >= 40 else "偏高，短期可能更低" if score >= 20 else "高檔，耐心等回檔")
