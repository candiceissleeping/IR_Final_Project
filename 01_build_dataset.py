"""步驟 1：建立「標題—個股—漲跌幅」資料集。

輸入（data/）：
  hk_news.tsv    id, t(unix), cat, out, src, mk(code:name:mkt|...), title
  hk_prices.csv  code, mkt, industry, dates(YYYYMMDD,...), closes(...)（以 tab 分隔）
輸出（out/）：
  dataset.csv    每列一則「只提及單一個股」的標題，含對應交易日漲跌幅
  build_stats.json 篩選各步驟的筆數
"""
from __future__ import annotations

import json
import re
from bisect import bisect_left, bisect_right
from collections import Counter
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from hk_utils import DATA, OUT, mask_title

TZ = timezone(timedelta(hours=8))
MAX_ABS_RET = 0.105  # 臺股漲跌幅限制 10%；超過者視為除權息、減資或無漲跌幅限制之異常值

stats: dict = {}

# ------------------------------------------------------------------ 讀新聞
rows = []
with open(DATA / "hk_news.tsv", encoding="utf-8") as f:
    for line in f:
        # 鉅亨網的「宏碁」「建碁」標註名稱前有看不見的 BOM（\ufeff），不去掉會比對不到標題
        p = line.replace("\ufeff", "").rstrip("\n").split("\t")
        if len(p) < 7:
            continue
        mk = [tuple(x.split(":")) for x in p[5].split("|") if x]
        rows.append({"id": int(p[0]), "t": int(p[1]), "cat": p[2], "out": int(p[3]), "src": p[4], "mk": mk, "title": p[6]})
news = pd.DataFrame(rows).drop_duplicates("id").reset_index(drop=True)
stats["news_with_tw_tag"] = len(news)

# ------------------------------------------------------------------ 公司名稱詞典
name_count: dict[str, Counter] = {}
mkt_of: dict[str, str] = {}
for mk in news["mk"]:
    for code, name, mkt in mk:
        name_count.setdefault(code, Counter())[name] += 1
        mkt_of[code] = mkt
is_stock = lambda c: re.fullmatch(r"[1-9]\d{3}", c) is not None  # 排除 ETF（00 開頭）與權證等
code_name = {c: cnt.most_common(1)[0][0] for c, cnt in name_count.items() if is_stock(c)}

alias2code: dict[str, str] = {}
for c, n in code_name.items():
    for a in {n, n.replace("-KY", ""), n.replace("*", ""), n.replace("-創", "")}:
        a = a.strip()
        if len(a) >= 2:
            alias2code.setdefault(a, c)
# 最長優先比對，避免「台塑」誤中「台塑化」
name_re = re.compile("|".join(re.escape(a) for a in sorted(alias2code, key=len, reverse=True)))
stats["dictionary_companies"] = len(code_name)
stats["dictionary_aliases"] = len(alias2code)

# ------------------------------------------------------------------ 標題對應股票
codes, masked = [], []
n_none = n_multi = 0
for title, mk in zip(news["title"], news["mk"]):
    tagged = {c for c, _, _ in mk}
    found = {alias2code[m.group(0)] for m in name_re.finditer(title)}
    hit = found & tagged
    if len(found) == 1 and len(hit) == 1:
        codes.append(next(iter(hit)))
    else:
        codes.append(None)
        if not found:
            n_none += 1
        else:
            n_multi += 1
    masked.append(mask_title(title, name_re))
news["code"] = codes
news["masked"] = masked
stats["title_no_company_name"] = n_none
stats["title_multi_or_untagged"] = n_multi
df = news[news["code"].notna()].copy()
stats["single_stock_headlines"] = len(df)

# ------------------------------------------------------------------ 股價
prices: dict[str, tuple[list[int], np.ndarray]] = {}
industry_of: dict[str, str] = {}
with open(DATA / "hk_prices.csv", encoding="utf-8") as f:
    for line in f:
        p = line.rstrip("\n").split("\t")
        if len(p) < 5 or not p[3]:
            continue
        industry_of[p[0]] = p[2]
        d = [int(x) for x in p[3].split(",")]
        c = np.array([float(x) if x not in ("", "null") else np.nan for x in p[4].split(",")])
        order = np.argsort(d)
        d = [d[i] for i in order]
        c = c[order]
        prices[p[0]] = (d, c)
stats["stocks_with_prices"] = len(prices)


def ret_at(code: str, i: int) -> float:
    d, c = prices[code]
    if i <= 0 or i >= len(d) or c[i - 1] <= 0:
        return np.nan
    return c[i] / c[i - 1] - 1


# 對齊方式
#  same（描述對齊）：交易日當天發布的新聞 → 當日漲跌幅；非交易日發布者不納入
#  react（反應對齊，proposal 原規則）：收盤(13:30)前 → 當日；收盤後或非交易日 → 下一交易日
rec = {k: [] for k in ("date", "hhmm", "is_td", "ret_same", "ret_react", "ret_prev", "ret_next", "td_same", "td_react")}
for code, t in zip(df["code"], df["t"]):
    dt = datetime.fromtimestamp(t, TZ)
    ymd = int(dt.strftime("%Y%m%d"))
    hhmm = dt.hour * 100 + dt.minute
    rec["date"].append(ymd)
    rec["hhmm"].append(hhmm)
    if code not in prices:
        for k in ("is_td", "ret_same", "ret_react", "ret_prev", "ret_next", "td_same", "td_react"):
            rec[k].append(np.nan)
        continue
    d, _ = prices[code]
    i = bisect_left(d, ymd)
    is_td = i < len(d) and d[i] == ymd
    rec["is_td"].append(float(is_td))
    if is_td:
        rec["ret_same"].append(ret_at(code, i))
        rec["ret_prev"].append(ret_at(code, i - 1))
        rec["ret_next"].append(ret_at(code, i + 1))
        rec["td_same"].append(d[i])
        j = i if hhmm < 1330 else i + 1
    else:
        rec["ret_same"].append(np.nan)
        rec["ret_prev"].append(np.nan)
        rec["ret_next"].append(np.nan)
        rec["td_same"].append(np.nan)
        j = bisect_right(d, ymd)
    rec["ret_react"].append(ret_at(code, j))
    rec["td_react"].append(d[j] if j < len(d) else np.nan)
for k, v in rec.items():
    df[k] = v

df["name"] = df["code"].map(code_name)
df["mkt"] = df["code"].map(mkt_of).map({"TWS": "上市", "TWG": "上櫃"})
df["year"] = df["date"] // 10000
# 系統自動產生的制式速報（遮蔽數字後文字完全相同），不屬於記者下標的用語，主實驗排除
df["is_template"] = df["title"].str.match(r"^(營收速報|鉅亨速報)").astype(int)
# 新上市櫃掛牌日的價格序列會與興櫃價格相接，漲跌幅不可比，排除
df["is_ipo"] = df["title"].str.contains(r"掛牌|蜜月|上市首日|上櫃首日|登錄興櫃|轉上市|轉上櫃").astype(int)
df["column"] = df["title"].str.extract(r"^〈([^〉]+)〉")[0]
# 大盤盤勢報導（〈台股開盤〉〈台股盤後〉等）：標題雖點名個股，但漲跌用語多半在描述指數（「漲逾200點」），
# 不能與個股漲跌幅比較，排除。以「漲跌字＋數字＋點」辨識指數點數的描述。
df["is_market"] = (df["column"].fillna("").str.startswith("台股") | (df["cat"] == "台股盤勢")
                   | df["title"].str.contains(r"[漲跌揚挫升降彈]\D{0,3}\d+(?:\.\d+)?\s*點")).astype(int)
df["session"] = pd.cut(df["hhmm"], [-1, 859, 1329, 2400], labels=["盤前", "盤中", "盤後"])

df["industry"] = df["code"].map(industry_of).replace("", np.nan)

stats["no_price_series"] = int(df["is_td"].isna().sum())
for col in ("ret_same", "ret_react"):
    bad = df[col].abs() > MAX_ABS_RET
    stats[f"{col}_outliers_dropped"] = int(bad.sum())
    df.loc[bad, col] = np.nan
stats["template_headlines"] = int(df["is_template"].sum())
stats["ipo_headlines"] = int(df["is_ipo"].sum())
stats["market_report_headlines"] = int(df["is_market"].sum())
stats["after_exclusions"] = int(((df["is_template"] == 0) & (df["is_ipo"] == 0) & (df["is_market"] == 0)).sum())
stats["usable_same"] = int(df["ret_same"].notna().sum())
stats["usable_same_nontemplate"] = int((df["ret_same"].notna() & (df["is_template"] == 0) & (df["is_ipo"] == 0) & (df["is_market"] == 0)).sum())
stats["by_year_same_nontemplate"] = {int(k): int(v) for k, v in df[df["ret_same"].notna() & (df["is_template"] == 0) & (df["is_ipo"] == 0) & (df["is_market"] == 0)].groupby("year").size().items()}
stats["by_year_react_nontemplate"] = {int(k): int(v) for k, v in df[df["ret_react"].notna() & (df["is_template"] == 0) & (df["is_ipo"] == 0) & (df["is_market"] == 0)].groupby("year").size().items()}
stats["usable_react"] = int(df["ret_react"].notna().sum())
stats["by_year_same"] = {int(k): int(v) for k, v in df[df["ret_same"].notna()].groupby("year").size().items()}
stats["by_year_react"] = {int(k): int(v) for k, v in df[df["ret_react"].notna()].groupby("year").size().items()}

cols = ["id", "t", "date", "hhmm", "session", "year", "code", "name", "mkt", "industry", "cat", "out", "src", "column", "is_template", "is_ipo", "is_market",
        "title", "masked", "is_td", "td_same", "td_react", "ret_same", "ret_react", "ret_prev", "ret_next"]
df[cols].to_csv(OUT / "dataset.csv", index=False)
# 全部（含多檔個股）標題的遮蔽文字：只供無監督步驟（PAT-tree 詞組、Word2Vec）使用
news["year"] = [datetime.fromtimestamp(t, TZ).year for t in news["t"]]
news[["id", "year", "masked"]].to_csv(OUT / "all_titles.csv", index=False)
json.dump({"alias2code": alias2code, "code_name": code_name}, open(OUT / "company_dict.json", "w", encoding="utf-8"), ensure_ascii=False)
json.dump(stats, open(OUT / "build_stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(stats, ensure_ascii=False, indent=1))
