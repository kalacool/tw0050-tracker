/**
 * 0050 盤中報價轉接 Worker
 *
 *   GET /quote?symbol=0050      即時報價（證交所 MIS，約延遲 5 秒；Worker 內快取 3 秒）
 *   GET /intraday?symbol=0050   今日（或最近交易日）的分 K ＋ 即時報價
 *
 * 排程（wrangler.toml 的 crons）：盤中每分鐘取樣 4 次（0/15/30/45 秒），合成一根分 K 存進 KV。
 * 所以就算沒人開網頁，分時線也是完整的。
 */

const MIS = "https://mis.twse.com.tw/stock/api/getStockInfo.jsp";
const UA = "Mozilla/5.0 (tw0050-tracker worker)";
const DEFAULT_SYMBOL = "0050";
const SAMPLES_PER_MINUTE = 4;

// ---------- 時間（台北） ----------
function taipeiNow() {
  const d = new Date(Date.now() + 8 * 3600 * 1000); // 用 UTC 方法讀就是台北時間
  return {
    ymd: d.toISOString().slice(0, 10).replaceAll("-", ""),
    hm: d.toISOString().slice(11, 16),
    dow: d.getUTCDay(),
    minutes: d.getUTCHours() * 60 + d.getUTCMinutes(),
  };
}
const inSession = (t) => t.dow >= 1 && t.dow <= 5 && t.minutes >= 9 * 60 && t.minutes <= 13 * 60 + 31;

// ---------- 證交所 MIS ----------
const num = (s) => {
  if (s == null || s === "-" || s === "") return null;
  const v = parseFloat(String(s).split("_")[0]);
  return Number.isFinite(v) && v > 0 ? v : null;
};

let cookie = ""; // MIS 偶爾要求先拿 session cookie
async function misFetch(symbol) {
  const url = `${MIS}?ex_ch=tse_${symbol}.tw&json=1&delay=0&_=${Date.now()}`;
  const headers = { "User-Agent": UA, Referer: "https://mis.twse.com.tw/stock/index.jsp", Accept: "application/json" };
  for (let attempt = 0; attempt < 2; attempt++) {
    const r = await fetch(url, { headers: cookie ? { ...headers, Cookie: cookie } : headers });
    const text = await r.text();
    try {
      const j = JSON.parse(text);
      if (j.msgArray && j.msgArray.length) return j.msgArray[0];
    } catch (_) { /* 不是 JSON，多半是要 cookie */ }
    const r0 = await fetch("https://mis.twse.com.tw/stock/index.jsp", { headers: { "User-Agent": UA } });
    cookie = (r0.headers.get("set-cookie") || "").split(";")[0];
  }
  throw new Error("MIS 沒有回傳資料");
}

let lastGood = {}; // symbol → 上一筆有成交價的報價（z 有時是 "-"）
function normalize(m) {
  const bid = num(m.b), ask = num(m.a);
  let price = num(m.z);
  const prev = lastGood[m.c];
  if (price == null) price = prev && prev.date === m.d ? prev.price : (bid && ask ? (bid + ask) / 2 : num(m.o) ?? num(m.y));
  const q = {
    symbol: m.c, name: m.n, date: m.d, time: m.t, ts: Number(m.tlong) || null,
    price, open: num(m.o), high: num(m.h), low: num(m.l), prevClose: num(m.y),
    volume: Number(m.v) || 0, // 累計成交量（張）
    bid, ask,
  };
  q.change = q.price != null && q.prevClose ? q.price - q.prevClose : null;
  q.changePct = q.change != null ? (q.change / q.prevClose) * 100 : null;
  if (num(m.z) != null) lastGood[m.c] = q;
  return q;
}

let cache = {}; // symbol → {at, q}
async function getQuote(symbol, maxAgeMs = 3000) {
  const c = cache[symbol];
  if (c && Date.now() - c.at < maxAgeMs) return c.q;
  const q = normalize(await misFetch(symbol));
  cache[symbol] = { at: Date.now(), q };
  return q;
}

// ---------- 分 K（KV） ----------
const barsKey = (symbol, ymd) => `bars:${symbol}:${ymd}`;
const latestKey = (symbol) => `latest:${symbol}`;

function mergeSamples(bars, samples) {
  // samples: 同一分鐘內的多筆報價 → 一根 {t,o,h,l,c,v}；v 是該分鐘結束時的累計量
  const byMin = new Map();
  for (const q of samples) {
    if (q.price == null || !q.time) continue;
    const t = q.time.slice(0, 5);
    const b = byMin.get(t);
    if (!b) byMin.set(t, { t, o: q.price, h: q.price, l: q.price, c: q.price, v: q.volume });
    else { b.h = Math.max(b.h, q.price); b.l = Math.min(b.l, q.price); b.c = q.price; b.v = Math.max(b.v, q.volume); }
  }
  const idx = new Map(bars.map((b, i) => [b.t, i]));
  for (const nb of byMin.values()) {
    if (idx.has(nb.t)) {
      const b = bars[idx.get(nb.t)];
      b.h = Math.max(b.h, nb.h); b.l = Math.min(b.l, nb.l); b.c = nb.c; b.v = Math.max(b.v, nb.v);
    } else bars.push(nb);
  }
  return bars.sort((a, b) => a.t.localeCompare(b.t));
}

async function sampleMinute(env, symbol) {
  const samples = [];
  for (let i = 0; i < SAMPLES_PER_MINUTE; i++) {
    try { samples.push(await getQuote(symbol, 0)); } catch (e) { console.log("sample fail", e.message); }
    if (i < SAMPLES_PER_MINUTE - 1) await new Promise((r) => setTimeout(r, 14000));
  }
  if (!samples.length) return;
  const ymd = samples[samples.length - 1].date;
  const key = barsKey(symbol, ymd);
  // 免費方案每天只有 1,000 次寫入：沒變就不寫，latest 一天只寫一次
  const old = await env.BARS.get(key);
  const stored = old ? JSON.parse(old) : { date: ymd, prevClose: samples[0].prevClose, bars: [] };
  stored.bars = mergeSamples(stored.bars, samples);
  stored.prevClose = samples[samples.length - 1].prevClose ?? stored.prevClose;
  const next = JSON.stringify(stored);
  if (next !== old) await env.BARS.put(key, next, { expirationTtl: 60 * 60 * 24 * 10 });
  if ((await env.BARS.get(latestKey(symbol))) !== ymd) await env.BARS.put(latestKey(symbol), ymd);
}

// ---------- HTTP ----------
function cors(env, body, status = 200, extra = {}) {
  return new Response(typeof body === "string" ? body : JSON.stringify(body), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      "Access-Control-Allow-Origin": env.ALLOWED_ORIGIN || "*",
      "Access-Control-Allow-Methods": "GET, OPTIONS",
      "Cache-Control": "no-store",
      ...extra,
    },
  });
}

export default {
  async fetch(req, env) {
    if (req.method === "OPTIONS") return cors(env, "", 204);
    const url = new URL(req.url);
    const symbol = (url.searchParams.get("symbol") || DEFAULT_SYMBOL).replace(/[^0-9A-Za-z]/g, "").slice(0, 8);
    try {
      if (url.pathname === "/quote") {
        const q = await getQuote(symbol);
        return cors(env, { ...q, session: inSession(taipeiNow()) });
      }
      if (url.pathname === "/intraday") {
        let q = null;
        try { q = await getQuote(symbol); } catch (e) { console.log("quote fail", e.message); }
        const ymd = q?.date || (await env.BARS.get(latestKey(symbol)));
        const stored = ymd ? await env.BARS.get(barsKey(symbol, ymd), "json") : null;
        let bars = stored?.bars ? [...stored.bars] : [];
        // 補上「這一分鐘」還沒被排程寫進 KV 的最新價
        if (q && q.date === ymd) bars = mergeSamples(bars, [q]);
        return cors(env, {
          date: ymd, prevClose: q?.prevClose ?? stored?.prevClose ?? null,
          bars, quote: q, session: inSession(taipeiNow()),
        });
      }
      return cors(env, { ok: true, endpoints: ["/quote?symbol=0050", "/intraday?symbol=0050"] });
    } catch (e) {
      return cors(env, { error: String(e.message || e) }, 502);
    }
  },

  async scheduled(event, env, ctx) {
    if (!inSession(taipeiNow())) return;
    const symbols = (env.SYMBOLS || DEFAULT_SYMBOL).split(",").map((s) => s.trim()).filter(Boolean);
    ctx.waitUntil(Promise.all(symbols.map((s) => sampleMinute(env, s))));
  },
};

