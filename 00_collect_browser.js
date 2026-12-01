/*
 * 步驟 0：資料蒐集（在瀏覽器的開發者工具 Console 執行）
 *
 * 本專題的資料是 2026-11-29 透過瀏覽器，在 https://news.cnyes.com/news/cat/tw_stock 頁面內
 * 以下列程式向鉅亨網的新聞列表與歷史股價介面逐頁取得，最後存成兩個檔案：
 *   hk_news.tsv   id, publishAt(unix), 分類, isOutsource, source, 個股標註(code:name:市場|...), 標題
 *   hk_prices.csv code, 市場(TWS 上市 / TWG 上櫃), 產業別, 交易日(YYYYMMDD,...), 收盤價(...)   ※以 tab 分隔
 * 產業別另取自證交所「本國上市／上櫃證券國際證券辨識號碼一覽表」（isin.twse.com.tw，strMode=2 與 4）。
 *
 * 注意：
 *  - 新聞列表介面每次查詢最多回傳 30 頁 × 30 則，因此以 7 天為一個視窗，超過時自動對半切。
 *  - 只保留網站有標註臺股個股（TWS / TWG）的新聞，只取標題與中繼資料，不取內文。
 *  - 一次只發 2 個請求。使用前請自行確認網站的使用條款，僅供課程研究使用。
 *
 * 用法：依序貼上 (1)(2)(3)。(1) 約 5 分鐘、(2) 約 3 分鐘，跑完 console 會印出 done。
 */

// ---------------------------------------------------------------- (1) 新聞標題
window.__newsJob = { state: { reqs: 0, wins: 0, errors: [], overflow: [], seenAll: 0 }, data: [], ids: new Set() };
(async () => {
  const job = window.__newsJob;
  const DAY = 86400;
  const t0 = Math.floor(new Date("2024-01-01T00:00:00+08:00").getTime() / 1000);
  const t1 = Math.floor(new Date("2026-01-01T00:00:00+08:00").getTime() / 1000);
  const queue = [];
  for (let s = t0; s < t1; s += 7 * DAY) queue.push([s, Math.min(s + 7 * DAY, t1) - 1]);
  const worker = async () => {
    while (queue.length) {
      const [start, end] = queue.shift();
      let page = 1, last = 1, split = false;
      while (page <= last) {
        const u = `https://api.cnyes.com/media/api/v1/newslist/category/tw_stock?startAt=${start}&endAt=${end}&limit=30&page=${page}`;
        let ok = false;
        for (let a = 0; a < 3 && !ok; a++) {
          try {
            const res = await fetch(u);
            if (res.status === 422) { split = true; break; }
            if (!res.ok) throw new Error("HTTP " + res.status);
            const d = (await res.json()).items || {};
            last = d.last_page || 1;
            if (last > 30) { split = true; break; }
            for (const x of d.data || []) {
              if (job.ids.has(x.newsId)) continue;
              job.ids.add(x.newsId);
              job.state.seenAll++;
              const tw = [], seen = new Set();
              for (const mk of x.market || []) {
                const s = mk.symbol || "";
                if ((s.startsWith("TWS:") || s.startsWith("TWG:")) && s.endsWith(":STOCK") && !seen.has(mk.code)) {
                  seen.add(mk.code); tw.push([mk.code, mk.name, s.slice(0, 3)]);
                }
              }
              if (tw.length === 0) continue;
              job.data.push({ id: x.newsId, t: x.publishAt, title: x.title, mk: tw, cat: x.categoryName || "", out: x.isOutsource ? 1 : 0, src: x.source || "" });
            }
            ok = true;
          } catch (e) { if (a === 2) job.state.errors.push(`${start} p${page}: ${e}`); }
        }
        job.state.reqs++;
        if (split) break;
        page++;
      }
      if (split) {
        const mid = Math.floor((start + end) / 2);
        if (end - start > DAY) queue.unshift([start, mid], [mid + 1, end]); else job.state.overflow.push(start);
      } else job.state.wins++;
    }
  };
  await Promise.all([worker(), worker()]);
  console.log("news done", job.data.length, "of", job.state.seenAll, job.state);
})();

// ---------------------------------------------------------------- (2) 每日收盤價（標題中出現名稱的個股）
window.__priceJob = { state: { done: 0, empty: 0, errors: [] }, data: {} };
(async () => {
  const job = window.__priceJob;
  const need = new Map();
  for (const x of window.__newsJob.data) for (const m of x.mk) {
    if (!/^[1-9]\d{3}$/.test(m[0])) continue;                       // 排除 ETF（00 開頭）等
    if (x.title.includes(m[1].replace("-KY", "").replace("*", ""))) need.set(m[0], m[2]);
  }
  const queue = [...need.entries()];
  const from = Math.floor(new Date("2026-01-05T00:00:00+08:00").getTime() / 1000);
  const to = Math.floor(new Date("2023-12-15T00:00:00+08:00").getTime() / 1000);
  const worker = async () => {
    while (queue.length) {
      const [code, mkt] = queue.shift();
      for (let a = 0; a < 3; a++) {
        try {
          const res = await fetch(`https://ws.api.cnyes.com/ws/api/v1/charting/history?resolution=D&symbol=${mkt}:${code}:STOCK&from=${from}&to=${to}`);
          if (!res.ok) throw new Error("HTTP " + res.status);
          const d = (await res.json()).data || {};
          const t = d.t || [];
          if (!t.length) job.state.empty++;
          job.data[code] = { mkt, d: t.map(v => new Date(v * 1000).toISOString().slice(0, 10).replace(/-/g, "")), c: d.c || [] };
          break;
        } catch (e) { if (a === 2) job.state.errors.push(`${code}: ${e}`); }
      }
      job.state.done++;
    }
  };
  await Promise.all([worker(), worker()]);
  console.log("price done", job.state);
})();

// ---------------------------------------------------------------- (3) 匯出成檔案
// industry：{ "2330": "半導體業", ... }；可留空物件 {}，產業別欄位即為空白
function exportFiles(industry = {}) {
  const clean = s => String(s || "").replace(/[\t\r\n]+/g, " ");
  const dl = (name, txt) => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([txt], { type: "text/plain;charset=utf-8" }));
    a.download = name; document.body.appendChild(a); a.click(); a.remove();
  };
  dl("hk_news.tsv", window.__newsJob.data.map(x =>
    [x.id, x.t, clean(x.cat), x.out, clean(x.src), x.mk.map(m => m.map(clean).join(":")).join("|"), clean(x.title)].join("\t")).join("\n") + "\n");
  setTimeout(() => dl("hk_prices.csv", Object.entries(window.__priceJob.data).filter(([, v]) => v.d.length).map(([code, v]) =>
    [code, v.mkt, industry[code] || "", v.d.join(","), v.c.join(",")].join("\t")).join("\n") + "\n"), 1500);
}
// exportFiles();
