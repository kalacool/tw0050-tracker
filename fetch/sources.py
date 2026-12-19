"""抓原始資料。每個函式都回傳欄位統一的 DataFrame，失敗時回傳 None（不讓整個流程掛掉）。

資料來源：
  FinMind  https://finmindtrade.com  （行情、法人、融資券、個股本益比）。可設環境變數 FINMIND_TOKEN 提高額度。
  yfinance （美股 VIX、成分股 forward PE、行情備援）
  CNN Fear & Greed（非官方端點）
  集保 TDCC 開放資料（股權分散表 → 受益人數，只有最新一週，靠每週累積成歷史）
"""
from __future__ import annotations

import io
import os
import time
import traceback

import numpy as np
import pandas as pd
import requests

FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
UA = {"User-Agent": "Mozilla/5.0 (tw0050-tracker)"}


def _log(msg):
    print(f"[sources] {msg}", flush=True)


def safe(fn):
    def wrap(*a, **kw):
        try:
            return fn(*a, **kw)
        except Exception as e:  # noqa: BLE001
            _log(f"{fn.__name__} 失敗：{e}")
            traceback.print_exc()
            return None
    wrap.__name__ = fn.__name__
    return wrap


def finmind(dataset: str, data_id: str | None, start: str) -> pd.DataFrame:
    params = {"dataset": dataset, "start_date": start}
    if data_id:
        params["data_id"] = data_id
    tok = os.environ.get("FINMIND_TOKEN")
    if tok:
        params["token"] = tok
    for attempt in range(3):
        r = requests.get(FINMIND_URL, params=params, timeout=60)
        if r.status_code == 200:
            j = r.json()
            if j.get("status") == 200:
                df = pd.DataFrame(j.get("data", []))
                if not df.empty:
                    df["date"] = pd.to_datetime(df["date"])
                return df
            raise RuntimeError(f"FinMind {dataset}: {j.get('msg')}")
        time.sleep(3 * (attempt + 1))
    r.raise_for_status()
    return pd.DataFrame()


# ---------- 行情 ----------
@safe
def price(etf: str, start: str) -> pd.DataFrame:
    df = finmind("TaiwanStockPrice", etf, start)
    if df is None or df.empty:
        raise RuntimeError("FinMind 無行情")
    out = pd.DataFrame({
        "date": df["date"], "open": df["open"], "high": df["max"], "low": df["min"],
        "close": df["close"], "volume": df["Trading_Volume"] / 1000.0,  # 張
    })
    return out[out["close"] > 0].sort_values("date").reset_index(drop=True)


@safe
def price_yf(etf: str, start: str) -> pd.DataFrame:
    import yfinance as yf
    h = yf.Ticker(f"{etf}.TW").history(start=start, auto_adjust=False, actions=False)
    h = h.reset_index()
    h["Date"] = pd.to_datetime(h["Date"]).dt.tz_localize(None).dt.normalize()
    return pd.DataFrame({"date": h["Date"], "open": h["Open"], "high": h["High"], "low": h["Low"],
                         "close": h["Close"], "volume": h["Volume"] / 1000.0})


# ---------- 法人 ----------
def _inst_pivot(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["net"] = df["buy"] - df["sell"]
    p = df.pivot_table(index="date", columns="name", values="net", aggfunc="sum").fillna(0)
    g = lambda *cols: sum(p[c] for c in cols if c in p.columns)  # noqa: E731
    out = pd.DataFrame({
        "foreign": g("Foreign_Investor", "Foreign_Dealer_Self"),
        "trust": g("Investment_Trust"),
        "dealer": g("Dealer_self", "Dealer_Hedging"),
    }).reset_index()
    return out


@safe
def etf_institutional(etf: str, start: str) -> pd.DataFrame:
    df = finmind("TaiwanStockInstitutionalInvestorsBuySell", etf, start)
    out = _inst_pivot(df)
    out[["foreign", "trust", "dealer"]] /= 1000.0  # 張
    return out


@safe
def market_institutional(start: str) -> pd.DataFrame:
    df = finmind("TaiwanStockTotalInstitutionalInvestors", None, start)
    out = _inst_pivot(df)
    out[["foreign", "trust", "dealer"]] /= 1e8  # 億元
    return out


@safe
def futures_inst(start: str) -> pd.DataFrame:
    """台指期（TX）外資未平倉淨部位（口）：多方未平倉 − 空方未平倉。"""
    df = finmind("TaiwanFuturesInstitutionalInvestors", "TX", start)
    inv_col = next(c for c in df.columns if "institutional" in c.lower() or "name" in c.lower())
    _log(f"期貨法人欄位：{list(df.columns)}；身分：{sorted(df[inv_col].astype(str).unique())}")
    f = df[df[inv_col].astype(str).str.contains("外資|Foreign", case=False, regex=True)]
    lo = next(c for c in df.columns if c.startswith("long_open_interest_balance_volume"))
    sh = next(c for c in df.columns if c.startswith("short_open_interest_balance_volume"))
    out = f.groupby("date")[[lo, sh]].sum().reset_index()
    out["net"] = pd.to_numeric(out[lo]) - pd.to_numeric(out[sh])
    _log(f"外資台指期淨部位：{len(out)} 天，最新 {out['date'].iloc[-1].date()} {int(out['net'].iloc[-1]):,} 口")
    return out[["date", "net"]]


@safe
def lev2_price(code: str, start: str) -> pd.DataFrame:
    df = finmind("TaiwanStockPrice", code, start)
    df = df[df["close"] > 0]
    return pd.DataFrame({"date": df["date"], "close2": df["close"], "money": df["Trading_money"]})


@safe
def holding_people(code: str, start: str) -> pd.DataFrame:
    """集保股權分散表（FinMind），取每週總持有人數。"""
    df = finmind("TaiwanStockHoldingSharesPer", code, start)
    _log(f"{code} 股權分散表欄位：{list(df.columns)}；分級：{sorted(df['HoldingSharesLevel'].astype(str).unique())[:20]}")
    tot = df[df["HoldingSharesLevel"].astype(str).str.contains("total|合計", case=False, regex=True)]
    if tot.empty:
        tot = df.groupby("date", as_index=False)["people"].sum()
    out = tot.groupby("date", as_index=False)["people"].sum()
    out["people"] = pd.to_numeric(out["people"], errors="coerce")
    return out


@safe
def margin(etf: str, start: str) -> pd.DataFrame:
    df = finmind("TaiwanStockMarginPurchaseShortSale", etf, start)
    return pd.DataFrame({"date": df["date"], "margin": df["MarginPurchaseTodayBalance"],
                         "short": df["ShortSaleTodayBalance"]})


# ---------- 評價 ----------
@safe
def stock_per(code: str, start: str) -> pd.DataFrame:
    df = finmind("TaiwanStockPER", code, start)
    return pd.DataFrame({"date": df["date"], "per": pd.to_numeric(df["PER"], errors="coerce")})


@safe
def forward_pe(code: str) -> dict:
    """先找台股代號在 Yahoo 的分析師 forward PE，台積電找不到時改用 TSM ADR。"""
    import yfinance as yf
    cands = [f"{code}.TW"] + (["TSM"] if code == "2330" else [])
    for t in cands:
        info = yf.Ticker(t).info or {}
        fpe = info.get("forwardPE")
        if fpe and 0 < fpe < 500:
            return {"fwd_pe": float(fpe), "trail_pe": info.get("trailingPE"), "src": f"Yahoo {t}"}
    return {"fwd_pe": None, "trail_pe": None, "src": "無"}


# ---------- 情緒 ----------
@safe
def vix(start: str) -> pd.DataFrame:
    import yfinance as yf
    h = yf.Ticker("^VIX").history(start=start).reset_index()
    h["Date"] = pd.to_datetime(h["Date"]).dt.tz_localize(None).dt.normalize()
    return pd.DataFrame({"date": h["Date"], "value": h["Close"]})


@safe
def fear_greed() -> pd.DataFrame:
    r = requests.get("https://production.dataviz.cnn.io/index/fearandgreed/graphdata",
                     headers=UA, timeout=30)
    r.raise_for_status()
    pts = r.json()["fear_and_greed_historical"]["data"]
    df = pd.DataFrame(pts)
    df["date"] = pd.to_datetime(df["x"], unit="ms").dt.normalize()
    return df.rename(columns={"y": "value"})[["date", "value"]].drop_duplicates("date", keep="last")


# ---------- 籌碼：受益人數 ----------
_TDCC = {}


def _tdcc_table() -> pd.DataFrame:
    """集保股權分散表（全市場，只有最新一週），一次執行只下載一次。"""
    if "t" not in _TDCC:
        r = requests.get("https://opendata.tdcc.com.tw/getOD.ashx?id=1-5", headers=UA, timeout=60)
        r.raise_for_status()
        t = pd.read_csv(io.StringIO(r.content.decode("utf-8-sig")), dtype=str)
        t.columns = [c.strip() for c in t.columns]
        _TDCC["t"] = t
    return _TDCC["t"]


@safe
def tdcc_holders(etf: str, history_csv: str) -> pd.DataFrame:
    """集保每週股權分散表只給最新一週；把它附加到 history_csv 累積成歷史。"""
    raw = _tdcc_table()
    row = raw[(raw["證券代號"].str.strip() == etf) & (raw["持股分級"].str.strip() == "17")]
    hist = pd.read_csv(history_csv, parse_dates=["date"]) if os.path.exists(history_csv) \
        else pd.DataFrame(columns=["date", "people"])
    if not row.empty:
        d = pd.to_datetime(row.iloc[0]["資料日期"].strip(), format="%Y%m%d")
        people = int(row.iloc[0]["人數"].replace(",", ""))
        hist = pd.concat([hist, pd.DataFrame([{"date": d, "people": people}])])
        hist["date"] = pd.to_datetime(hist["date"])
        hist = hist.drop_duplicates("date", keep="last").sort_values("date")
        os.makedirs(os.path.dirname(history_csv), exist_ok=True)
        hist.to_csv(history_csv, index=False)
    return hist


# ---------- 台股恐慌指數的原料 ----------
@safe
def taiex(start: str) -> pd.DataFrame:
    """加權指數日線：先用 FinMind（data_id=TAIEX），失敗改 yfinance ^TWII。"""
    try:
        df = finmind("TaiwanStockPrice", "TAIEX", start)
        if df is not None and not df.empty:
            return pd.DataFrame({"date": df["date"], "high": df["max"], "low": df["min"], "close": df["close"]})
    except Exception as e:  # noqa: BLE001
        _log(f"FinMind TAIEX 失敗，改用 yfinance：{e}")
    import yfinance as yf
    h = yf.Ticker("^TWII").history(start=start).reset_index()
    h["Date"] = pd.to_datetime(h["Date"]).dt.tz_localize(None).dt.normalize()
    return pd.DataFrame({"date": h["Date"], "high": h["High"], "low": h["Low"], "close": h["Close"]})


@safe
def margin_maintenance(start: str) -> pd.DataFrame:
    """大盤融資維持率（%）。欄位名稱不確定，取 date 以外第一個數值欄位。"""
    df = finmind("TaiwanTotalExchangeMarginMaintenance", None, start)
    num = [c for c in df.columns if c != "date" and pd.api.types.is_numeric_dtype(df[c])]
    if not num:
        raise RuntimeError(f"找不到數值欄位：{list(df.columns)}")
    _log(f"融資維持率欄位：{num[0]}")
    return pd.DataFrame({"date": df["date"], "value": df[num[0]]})


TWSE = "https://www.twse.com.tw/rwd/zh/marginTrading"


def _twse_json(path: str, **params):
    params["response"] = "json"
    r = requests.get(f"{TWSE}/{path}", params=params, headers=UA, timeout=20)
    r.raise_for_status()
    j = r.json()
    if j.get("stat") != "OK":
        raise RuntimeError(f"{path} stat={j.get('stat')}")
    return j


@safe
def twse_credit(cache_csv: str, backfill_from: str = "2026-08-03") -> pd.DataFrame:
    """證交所臺股儀表板的信用交易資料（2026/8/3 起提供）。

    BFIJ3U：整體融資擔保維持率、低於門檻戶數、追繳戶數/金額、處分戶數/金額（一天一筆）
    MI_MARGN_TREND：上市融資金額餘額（近 30 天）
    每天跑一次，累積到 cache_csv；第一次會把 backfill_from 之後的日子補齊。
    """
    import time
    cols = ["date", "keep_rate", "below_acc", "call_acc", "call_amt", "exe_acc", "exe_amt", "margin_amt"]
    if os.path.exists(cache_csv):
        hist = pd.read_csv(cache_csv, parse_dates=["date"])
    else:
        hist = pd.DataFrame(columns=cols)
    have = set(pd.to_datetime(hist["date"]).dt.strftime("%Y%m%d")) if len(hist) else set()
    today = pd.Timestamp.now(tz="Asia/Taipei").tz_localize(None).normalize()
    days = pd.bdate_range(pd.Timestamp(backfill_from), today)
    todo = [d for d in days if d.strftime("%Y%m%d") not in have][-160:]
    rows = []
    for d in todo:
        try:
            j = _twse_json("BFIJ3U", date=d.strftime("%Y%m%d"))
        except Exception as e:  # noqa: BLE001
            _log(f"BFIJ3U {d:%Y%m%d}: {e}")
            time.sleep(0.4)
            continue
        if j.get("date") != d.strftime("%Y%m%d") or j.get("keepRate") in (None, ""):
            time.sleep(0.4)
            continue  # 休市或還沒公布
        rows.append({"date": d, "keep_rate": j.get("keepRate"), "below_acc": j.get("belowAccNum"),
                     "call_acc": j.get("callAccNum"), "call_amt": j.get("callAmt"),
                     "exe_acc": j.get("exeAccNum"), "exe_amt": j.get("exeAmt"), "margin_amt": np.nan})
        time.sleep(0.4)
    if rows:
        hist = pd.concat([hist, pd.DataFrame(rows)], ignore_index=True)
    hist["date"] = pd.to_datetime(hist["date"])
    try:
        j = _twse_json("MI_MARGN_TREND", date=today.strftime("%Y%m%d"), days=30)
        tr = pd.DataFrame(j.get("data") or [])
        if not tr.empty:
            tr["date"] = pd.to_datetime(tr["date"])
            amt = tr.set_index("date")["marginAmt"].astype(float) / 1e5  # 千元 → 億元
            hist = hist.set_index("date")
            hist["margin_amt"] = hist["margin_amt"].astype(float)
            for d, v in amt.items():
                if d in hist.index:
                    hist.loc[d, "margin_amt"] = v
            hist = hist.reset_index()
    except Exception as e:  # noqa: BLE001
        _log(f"MI_MARGN_TREND: {e}")
    hist = hist.drop_duplicates("date", keep="last").sort_values("date")
    os.makedirs(os.path.dirname(cache_csv), exist_ok=True)
    hist[cols].to_csv(cache_csv, index=False)
    _log(f"信用交易儀表板：{len(hist)} 天，新增 {len(rows)}")
    return hist[cols] if len(hist) else None


@safe
def market_turnover(cache_csv: str, start: str = "2016-01-01") -> pd.DataFrame:
    """上市每日成交金額（證交所 FMTQIK，一次一個月），累積到 cache_csv；只補缺的月份與最近兩個月。"""
    import time
    if os.path.exists(cache_csv):
        hist = pd.read_csv(cache_csv, parse_dates=["date"])
    else:
        hist = pd.DataFrame(columns=["date", "turnover"])
    have = set(pd.to_datetime(hist["date"]).dt.strftime("%Y%m")) if len(hist) else set()
    today = pd.Timestamp.now(tz="Asia/Taipei").tz_localize(None)
    months = pd.period_range(pd.Timestamp(start), today, freq="M")
    recent = {str(m).replace("-", "") for m in months[-2:]}
    todo = [m for m in months if str(m).replace("-", "") not in have or str(m).replace("-", "") in recent]
    rows = []
    for m in todo:
        ym = str(m).replace("-", "")
        try:
            r = requests.get("https://www.twse.com.tw/rwd/zh/afterTrading/FMTQIK",
                             params={"response": "json", "date": ym + "01"}, headers=UA, timeout=20)
            r.raise_for_status()
            j = r.json()
            for row in j.get("data") or []:
                y, mo, d = row[0].strip().split("/")
                rows.append({"date": pd.Timestamp(int(y) + 1911, int(mo), int(d)),
                             "turnover": float(str(row[2]).replace(",", "")) / 1e8})
        except Exception as e:  # noqa: BLE001
            _log(f"FMTQIK {ym}: {e}")
        time.sleep(0.6)
    if rows:
        hist = pd.concat([hist, pd.DataFrame(rows)], ignore_index=True)
    hist["date"] = pd.to_datetime(hist["date"])
    hist = hist.drop_duplicates("date", keep="last").sort_values("date")
    os.makedirs(os.path.dirname(cache_csv), exist_ok=True)
    hist.to_csv(cache_csv, index=False)
    _log(f"上市成交金額：{len(hist)} 天（新抓 {len(todo)} 個月）")
    return hist


def load_all(cfg: dict, data_dir: str) -> dict:
    etf, start = cfg["etf"], cfg["start_date"]
    raw: dict = {"mock": False}
    raw["price"] = price(etf, start)
    if raw["price"] is None or raw["price"].empty:
        raw["price"] = price_yf(etf, start)
    raw["etf_inst"] = None  # 0050 本身的法人買賣超主要是造市與套利，不顯示
    raw["mkt_inst"] = market_institutional(start)
    raw["margin"] = margin(etf, start)
    top = cfg["holdings"]["items"][: cfg["forward_pe_top_n"]]
    raw["per"] = {h["code"]: stock_per(h["code"], start) for h in top}
    raw["fwd"] = {h["code"]: forward_pe(h["code"]) for h in top}
    raw["vix"] = vix(start)
    raw["fg"] = fear_greed()
    raw["taiex"] = taiex(start)
    raw["mm"] = None  # 待找到大盤融資維持率的資料來源（FinMind 沒有這個資料集）
    raw["fut_inst"] = futures_inst(cfg["start_date"])
    raw["mkt_turnover"] = market_turnover(os.path.join(data_dir, "market_turnover.csv"), cfg["start_date"])
    raw["lev2_price"] = lev2_price("00631L", cfg["start_date"])
    raw["lev2_margin"] = margin("00631L", cfg["start_date"])
    # FinMind 的股權分散表要付費；改用集保公開資料，從現在開始每週累積
    raw["lev2_hold"] = tdcc_holders("00631L", os.path.join(data_dir, "holders_00631L.csv"))
    raw["credit"] = twse_credit(os.path.join(data_dir, "credit_history.csv"))
    raw["holders"] = tdcc_holders(etf, os.path.join(data_dir, "holders_history.csv"))
    return raw
