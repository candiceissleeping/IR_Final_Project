"""步驟 6（延伸分析，初步）：沒提股價的新聞，股價是不是在新聞之前就先動了？

只看完全沒提股價的標題（不含任何漲跌用語，也不含「股價、收盤、買超」等字），
比較新聞之前三天、當天、之後三天的漲跌（扣掉大盤），並找出哪些事件用語之前已經先動。
做法和 03 的用語對照表相同：2024 年找用語（t 檢定，FDR 5%），2025 年驗證。

輸出（都是彙總結果，不含逐則標題）：
  pre_news_summary.json   整體數字、各時間窗通過檢定的用語數、隨機打亂的對照
  pre_news_terms.csv      通過檢定的事件用語（以之前三天或以當天為準）：兩年的平均、信賴區間、對照窗，
                          以及「之前三天 − 對照窗」「之前每天 − 當天」兩個差距

限制見 docs/pre_news.md：股價未還原除權息；「大盤」是全部個股當日漲跌的平均。
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, ttest_1samp
from sklearn.feature_extraction.text import CountVectorizer

from hk_utils import DATA, MAX_ABS_RET, OUT, SEED, load_dataset

rng = np.random.default_rng(SEED)
WINDOWS = {"pre3": "之前三天", "day0": "當天", "post3": "之後三天", "placebo": "對照窗（前 13 到 11 天）"}
MIN_DF, N_BOOT, N_PERM = 40, 4000, 20

# ------------------------------------------------------------------ 股價：三個來源合併成每檔個股的收盤價序列
px: dict[str, dict[int, float]] = {}
if (DATA / "hk_prices.csv").exists():                      # 鉅亨網蒐集的收盤價：code, mkt, industry, dates, closes
    for line in open(DATA / "hk_prices.csv", encoding="utf-8"):
        f = line.rstrip("\n").split("\t")
        if len(f) >= 5:
            px[f[0]] = dict(zip(map(int, f[3].split(",")), map(float, f[4].split(","))))
frames = []
if (DATA / "prices.csv.gz").exists():
    a = pd.read_csv(DATA / "prices.csv.gz", dtype={"股號": str})[["股號", "日期", "收"]]
    a.columns = ["code", "date", "close"]; frames.append(a)
if (DATA / "otc_extra.csv").exists():
    b = pd.read_csv(DATA / "otc_extra.csv", header=None, dtype={0: str})[[0, 1, 5]]
    b.columns = ["code", "date", "close"]; frames.append(b)
if frames:
    p = pd.concat(frames).dropna()
    p = p[p["close"] > 0]
    p["date"] = p["date"].astype(str).str.replace("-", "").astype(int)
    for code, g in p.groupby("code"):
        d = px.setdefault(code, {})
        d.update({k: v for k, v in zip(g["date"], g["close"]) if k not in d})

series, daily = {}, []
for code, v in px.items():
    ds = np.array(sorted(v)); cs = np.array([v[d] for d in ds])
    r = np.full(len(ds), np.nan); r[1:] = cs[1:] / cs[:-1] - 1
    r[np.abs(r) > MAX_ABS_RET] = np.nan                    # 超過漲跌幅限制者視為異常（多為除權息、減資）
    series[code] = (ds, r); daily.append(pd.DataFrame({"d": ds, "r": r}))
market = pd.concat(daily).dropna().groupby("d")["r"].mean()  # 大盤：全部個股當日漲跌的平均

# ------------------------------------------------------------------ 每則標題的四個時間窗（扣大盤，單位 %）
df = load_dataset("same")
df = df[df["ret"].notna() & df["td_same"].notna()].copy()
rows = []
for code, td, sess in zip(df["code"].astype(str), df["td_same"].astype(int), df["session"].astype(str)):
    v = (np.nan,) * 5
    if code in series:
        ds, r = series[code]; i = int(np.searchsorted(ds, td))
        if i < len(ds) and ds[i] == td:
            if sess == "盤前":                              # 盤前標題描述前一交易日（同 load_dataset）
                i -= 1
            if i - 13 >= 1 and i + 3 < len(ds):
                ab = r[i - 13:i + 4] - market.reindex(ds[i - 13:i + 4]).to_numpy()
                if not (np.isnan(ab[10:13]).all() or np.isnan(ab[13])):
                    v = (np.nansum(ab[10:13]), ab[13], np.nansum(ab[14:]), np.nansum(ab[0:3]), ds[i])
    rows.append(v)
w = np.array(rows)
for j, k in enumerate(WINDOWS):
    df[k] = w[:, j] * 100
df["d0"] = w[:, 4]
df = df[df["pre3"].notna()].copy(); df["d0"] = df["d0"].astype(int)
df["pre_minus_placebo"] = df["pre3"] - df["placebo"]        # 之前三天比「平常的三天」多漲多少（兩者都是三天，可以直接比）
df["perday_minus_day0"] = df["pre3"] / 3 - df["day0"]       # 之前三天的每日平均，減掉當天
DIFFS = {"pre_minus_placebo": "之前三天 − 對照窗", "perday_minus_day0": "之前每天 − 當天"}

# ------------------------------------------------------------------ 只留完全沒提股價的標題
lex = pd.read_csv(OUT / "lexicon.csv")["term"].astype(str).tolist()
if (OUT / "lexicon_all_terms.csv").exists():
    lex += pd.read_csv(OUT / "lexicon_all_terms.csv")["term"].astype(str).tolist()
PRICE_RE = re.compile("|".join(map(re.escape, sorted(set(lex), key=len, reverse=True)))
                      + r"|[漲跌挫飆崩瀉摔揚噴彈殺升降紅黑攻]|新高|新低|走高|走低|亮燈|鎖死|利多|利空"
                      + r"|股價|收盤|盤中|開盤|早盤|尾盤|爆量|買超|賣超|連[0-9一二三四五六七八九]")
ev = df[~df["masked"].astype(str).str.contains(PRICE_RE)].copy()
print(f"有前後股價的標題 {len(df)}，其中完全沒提股價的 {len(ev)}（{len(ev) / len(df):.0%}）")


def event_ci(g: pd.DataFrame, col: str, stat=None):
    """每檔股票每天只算一次；以日期為單位重抽（同一天的股票彼此相關）。回傳事件數、平均、95% 區間。"""
    e = g.drop_duplicates(["code", "d0"])
    x = e[col] if stat is None else stat(e[col])
    by = pd.DataFrame({"d": e["d0"].to_numpy(), "x": np.asarray(x, dtype=float)}).groupby("d")["x"].agg(["sum", "count"])
    if len(by) < 2:
        return len(e), float(np.mean(x)) if len(e) else np.nan, np.nan, np.nan
    s, c = by["sum"].to_numpy(), by["count"].to_numpy()
    idx = rng.integers(0, len(s), (N_BOOT, len(s)))
    bs = s[idx].sum(1) / c[idx].sum(1)
    return len(e), float(np.mean(x)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


summary: dict = {"n_headlines_with_prices": int(len(df)), "n_headlines_no_price_words": int(len(ev)),
                 "n_events_no_price_words": int(len(ev.drop_duplicates(["code", "d0"]))), "overall": {}, "screening": {}}
for y in (2024, 2025):
    g = ev[ev["year"] == y]
    for k in list(WINDOWS) + list(DIFFS):
        n, mu, lo, hi = event_ci(g, k)
        summary["overall"][f"{y}_{k}"] = {"events": n, "mean": mu, "lo": lo, "hi": hi}
n, mu, lo, hi = event_ci(ev, "pre3", stat=lambda s: s > 5)
any3 = pd.concat([pd.DataFrame({"d": ds[3:], "x": (pd.Series(r).rolling(3).sum().to_numpy()[3:]
                                                   - market.reindex(ds).rolling(3).sum().to_numpy()[3:]) * 100})
                  for ds, r in series.values()]).dropna()
any3 = any3[any3["d"] >= 20240101]
summary["share_up_over_5pct"] = {"pre3": mu, "lo": lo, "hi": hi, "placebo_window": float((ev.drop_duplicates(["code", "d0"])["placebo"] > 5).mean()),
                                 "any_stock_any_3_days": float((any3["x"] > 5).mean())}

# ------------------------------------------------------------------ 找用語：2024 年的字元 2–4 gram，t 檢定 + FDR 5%
a24, a25 = ev[ev["year"] == 2024], ev[ev["year"] == 2025]
cv = CountVectorizer(analyzer="char", ngram_range=(2, 4), binary=True, min_df=MIN_DF)
A = cv.fit_transform(a24["masked"].astype(str)).tocsc(); B = cv.transform(a25["masked"].astype(str)).tocsc()
terms = np.array(cv.get_feature_names_out())
BAD = re.compile(r"[\s　〈〉《》【】「」，、：:；。！？!?\-—／/()（）〔〕\[\]○＊*#＃A-Za-z0-9]")
cand = np.array([j for j, t in enumerate(terms) if not BAD.search(t)])


def n_pass(x: np.ndarray) -> int:
    p = np.sort([ttest_1samp(x[A[:, j].indices], x.mean()).pvalue for j in cand])
    k = np.where(p <= 0.05 * (np.arange(len(p)) + 1) / len(p))[0]
    return int(k.max() + 1) if len(k) else 0


def screen(col: str) -> pd.DataFrame:
    x, y = a24[col].to_numpy(), a25[col].to_numpy(); m24 = x.mean()
    t = pd.DataFrame([{"term": terms[j], "n24": A[:, j].nnz, "mean24": x[A[:, j].indices].mean(),
                       "p": ttest_1samp(x[A[:, j].indices], m24).pvalue, "n25": B[:, j].nnz,
                       "mean25": y[B[:, j].indices].mean() if B[:, j].nnz else np.nan} for j in cand]).sort_values("p").reset_index(drop=True)
    ok = t["p"] <= 0.05 * (np.arange(len(t)) + 1) / len(t)
    t = t[t.index <= (t.index[ok].max() if ok.any() else -1)]
    keep = []                                              # 去掉被較長用語包含、出現次數又差不多的片段
    for _, r in t.sort_values("term", key=lambda c: -c.str.len()).iterrows():
        if not any(r["term"] in q["term"] and abs(q["n24"] - r["n24"]) <= 0.2 * r["n24"] for q in keep):
            keep.append(r)
    s = pd.DataFrame(keep); v = s[s["n25"] >= 20] if len(s) else s
    summary["screening"][col] = {"window": WINDOWS[col], "candidates": int(len(cand)), "pass_fdr": int(len(t)), "after_dedup": int(len(s)),
                                 "validated_terms": int(len(v)),
                                 "spearman_2024_2025": float(spearmanr(v["mean24"], v["mean25"]).statistic) if len(v) >= 5 else None,
                                 "direction_consistent": float(((v["mean24"] > m24) == (v["mean25"] > y.mean())).mean()) if len(v) else None,
                                 "base_mean_2024": float(m24), "base_mean_2025": float(y.mean())}
    return s


sel = {k: screen(k) for k in WINDOWS}
x24 = a24["pre3"].to_numpy()
summary["permutation_pre3"] = {"actual": n_pass(x24), "shuffled": [n_pass(rng.permutation(x24)) for _ in range(N_PERM)]}

# ------------------------------------------------------------------ 通過檢定的用語：以事件為單位的平均與信賴區間
out = []
chosen = pd.concat([sel["pre3"].assign(selected_on="之前三天"), sel["day0"].assign(selected_on="當天")]).drop_duplicates("term")
for _, r in chosen.iterrows():
    g = ev[ev["masked"].astype(str).str.contains(r["term"], regex=False)]
    row = {"term": r["term"], "selected_on": r["selected_on"], "headlines_2024": int(r["n24"]), "headlines_2025": int(r["n25"])}
    for y in (2024, 2025):
        gy = g[g["year"] == y]
        for k in ("pre3", "placebo", "day0", "post3", "pre_minus_placebo", "perday_minus_day0"):
            n, mu, lo, hi = event_ci(gy, k)
            row[f"events_{y}"] = n
            row[f"{k}_{y}"], row[f"{k}_{y}_lo"], row[f"{k}_{y}_hi"] = mu, lo, hi
    b24, b25 = summary["overall"]["2024_pre3"]["mean"], summary["overall"]["2025_pre3"]["mean"]     # 一般沒提股價的新聞
    row["above_base_2024"] = bool(row["pre3_2024"] > b24)
    enough = row["events_2025"] >= 30
    # 2025 年是否確認：(1) 和 0 比，新聞前股價確實有動；(2) 和一般沒提股價的新聞比，動得更多（或更少）
    row["confirmed_vs_zero"] = bool(enough and np.sign(row["pre3_2024"]) == np.sign(row["pre3_2025"]) and not (row["pre3_2025_lo"] <= 0 <= row["pre3_2025_hi"]))
    row["confirmed_vs_base"] = bool(enough and ((row["pre3_2024"] > b24 and row["pre3_2025_lo"] > b25) or (row["pre3_2024"] < b24 and row["pre3_2025_hi"] < b25)))
    # 和平常的三天比：兩年的信賴區間都不含 0
    row["more_than_placebo_both_years"] = bool(row["pre_minus_placebo_2024_lo"] > 0 and row["pre_minus_placebo_2025_lo"] > 0)
    out.append(row)
res = pd.DataFrame(out).sort_values("pre3_2024", ascending=False)
res.to_csv(OUT / "pre_news_terms.csv", index=False)
pre = res[res["selected_on"] == "之前三天"]
summary["confirmed_terms"] = {"more_than_usual_before": pre[pre["confirmed_vs_base"] & pre["above_base_2024"]]["term"].tolist(),
                              "less_than_usual_before": pre[pre["confirmed_vs_base"] & ~pre["above_base_2024"]]["term"].tolist(),
                              "not_confirmed": pre[~pre["confirmed_vs_base"]]["term"].tolist(),
                              "more_than_placebo_both_years": res[res["more_than_placebo_both_years"]]["term"].tolist()}
json.dump(summary, open(OUT / "pre_news_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

o = summary["overall"]
print("沒提股價的新聞（扣大盤，%）：" + "；".join(f"{y} 年 之前三天 {o[f'{y}_pre3']['mean']:+.2f} [{o[f'{y}_pre3']['lo']:+.2f}, {o[f'{y}_pre3']['hi']:+.2f}]、"
                                        f"當天 {o[f'{y}_day0']['mean']:+.2f}、之後三天 {o[f'{y}_post3']['mean']:+.2f}、對照窗 {o[f'{y}_placebo']['mean']:+.2f}" for y in (2024, 2025)))
for k, s in summary["screening"].items():
    print(f"{s['window']}：通過檢定 {s['pass_fdr']}，去重後 {s['after_dedup']}，兩年等級相關 {s['spearman_2024_2025']}，方向一致 {s['direction_consistent']}")
print("隨機打亂後通過檢定的用語數：", summary["permutation_pre3"])
show = pre[pre["confirmed_vs_base"]][["term", "events_2024", "pre3_2024", "pre3_2024_lo", "pre3_2024_hi", "events_2025", "pre3_2025", "pre3_2025_lo", "pre3_2025_hi",
                                     "placebo_2024", "placebo_2025", "post3_2024", "post3_2025"]]
print(show.round(2).to_string(index=False))
