# 0050 追蹤器

收盤後自動抓資料、算指標，輸出 `docs/data.json`；`docs/index.html` 是讀這個檔的靜態看盤頁。GitHub Actions 每個交易日 18:30 自動更新，GitHub Pages 直接提供網頁，完全免費、不需要伺服器。

## 功能
- K 線、MA20/60/240、布林通道、成交量；副圖可切換 RSI / MACD / KD / 布林 %b / 布林帶寬
- 成分股權重（`config.json` 的 `holdings`）
- 本益比河流圖：前 N 大成分股 trailing PE 的加權調和平均當作 0050 本益比代理值，河道取 5 年百分位
- 前瞻本益比：前 N 大（預設 5）的 Yahoo 分析師 Forward PE 加權調和平均；台積電找不到時改用 TSM ADR
- 恐慌指數：台股恐慌指數、美股 VIX、CNN Fear & Greed
- 籌碼：全市場三大法人、融資餘額、受益人數（集保，每週累積）。0050 本身的法人買賣超主要反映造市與套利，容易誤讀，所以不顯示
- 走勢信心預測：20 日 block bootstrap 機率區間，附回測區間命中率與方向命中率
- 盤中即時：今日分時線（以昨收為基準的紅綠面積圖）＋每分鐘量，報價卡盤中每 5 秒更新
- 進場環境指數 0–100：市場恐慌 60%（美股 VIX ＋台股恐慌指數）＋評價 40%（本益比 5 年百分位）。分數越高代表越恐慌、估值越不貴，歷史上之後一年的報酬偏高；但短期常常還會再跌。它描述的是市場狀態，不是買賣訊號：公平回測（每週存一樣多的錢）下，用它調整扣款金額並沒有贏過固定定期定額
- 台股恐慌指數 0–100：加權指數 20 日波動率、距一年高點跌幅（大盤融資維持率待接），各自跟過去 5 年比百分位後取平均（方法參考 ToAlpha 公開的算法）
- 今天買還是再等幾天：依今天的恐慌程度與漲跌幅，從歷史挑出相似的日子，統計之後 5/10/20 天出現更低價的機率、到期再買比今天貴的機率，以及各掛單價的成交機率
- K 線可切換日 / 週 / 月，布林通道含中線

## 部署（大約 10 分鐘）
1. 在你的個人 GitHub 開一個新 repo，把整個資料夾推上去。
2. （建議）到 https://finmindtrade.com 註冊免費帳號，把 API token 存成 repo secret `FINMIND_TOKEN`。不設也能跑，只是額度比較低。
3. Settings → Pages → Source 選 `Deploy from a branch`，Branch 選 `main`、資料夾選 `/docs`。
4. Actions → `update-data` → **Run workflow**，手動跑第一次。跑完 `docs/data.json` 就會換成真實資料（頁面上方的「示範模式」橫幅會消失）。

## 盤中即時走勢（Cloudflare Worker，免費）
瀏覽器不能直接呼叫證交所報價（沒開放 CORS），所以用一個 Worker 轉接；Worker 也會在盤中每分鐘取樣 4 次，把分 K 存進 KV，所以任何時候打開網頁都能看到從開盤到現在的完整分時線。

```bash
cd worker
npx wrangler login
npx wrangler kv namespace create BARS     # 把印出來的 id 貼進 wrangler.toml
npx wrangler deploy                       # 會印出網址，例如 https://tw0050-intraday.你的帳號.workers.dev
curl "https://tw0050-intraday.你的帳號.workers.dev/quote?symbol=0050"   # 測試一下
```

接著把網址填進 `config.json` 的 `"intraday_api"`，推上 GitHub，等下一次 `update-data` 跑完（或手動執行一次）就會生效。
安全起見，建議把 `wrangler.toml` 的 `ALLOWED_ORIGIN` 改成你的 GitHub Pages 網址再部署一次。

- 報價約延遲 5 秒；網頁盤中每 5 秒更新報價、每 60 秒重新抓分 K。
- 分 K 是每 15 秒一個取樣點合成的，最高最低點是近似值。
- 證交所 MIS 介面不是正式公開的 API，請不要把輪詢間隔調得太短。
- 用量：每個交易日大約 270 次 KV 寫入，在免費額度內。
- 沒有填 `intraday_api` 時，網頁會顯示模擬的分時線（標示「示範資料」）。

本機測試：
```bash
pip install -r requirements.txt
python -m fetch.build          # 真實資料
python -m fetch.build --mock   # 模擬資料（不連網）
cd docs && python -m http.server 8000   # 開 http://localhost:8000
```

## 需要手動維護的地方
- **成分股權重**：每季換股（3/6/9/12 月第三個星期五收盤後生效）後，更新 `config.json` → `holdings`。可以從元大投信 0050 頁面的「持股權重」複製。
- **股票分割**：`config.json` → `splits`。目前已經寫入 2025-06-18 的一拆四；程式會自動判斷資料來源有沒有調整過。

## 待辦 / 下一步
- [ ] 台股恐慌指數補上：大盤融資維持率（FinMind 沒有，需要另找來源）、跌停家數比例、52 週新低比例、站上 200 日線比例（全市場個股資料）
- [ ] 台指 VIX（期交所），每天累積
- [ ] 折溢價、盤中參考淨值
- [ ] 流通單位數變化（申購贖回）
- [ ] 自動抓成分股權重（取代手動 `holdings`）
- [ ] Telegram 推播：訊號跨過門檻、VIX > 30、布林帶寬創一年新低
- [ ] 加碼策略回測：照訊號調整定期定額金額，跟固定扣款比較

## 注意
- 本益比河流用的是「代理值」，權重固定為最新權重，越早期的數字越不準。
- 第一次跑真實資料時，FinMind 部分資料集（例如股權分散表）可能需要付費等級；程式遇到抓不到的資料會跳過，頁面顯示「暫無資料」，不會整個掛掉。請看 Actions log 裡 `[sources] ... 失敗` 的訊息。
- 訊號和預測都只是統計模型，不構成投資建議。
