"""步驟 1b：以多家媒體的公開資料集建立「標題—個股—漲跌幅」資料集。

和 01_build_dataset.py 輸出相同欄位（另加 media、url），02／03 不需要改方法就能接著跑。

輸入（HK_DATA 指向的資料夾）：
  tw_single_stock_titles_2024_2025.csv  粗篩後的單一個股標題（網站名稱已去除）
  news_titles/*.parquet                 全部標題；用來補宏碁、建碁，以及多檔個股標題的文字
  prices.csv.gz                         股號,日期,開,高,低,收,參考價,來源
  otc_extra.csv                         補抓的股價（data_prep/fetch_otc_finmind.py 的輸出，無表頭；可省略）
  finmind_stock_info.json, ratio.json
輸出（HK_OUT）：dataset.csv、all_titles.csv、build_stats.json

用法：
  HK_OUT=out_checks/public_media     python 01b_build_dataset_multi.py
  HK_OUT=out_checks/public_cnyes     python 01b_build_dataset_multi.py --media 鉅亨網
  HK_OUT=out_checks/public_media_adj python 01b_build_dataset_multi.py --align adj

--align same（預設）：對應發布當日，與初始版本主實驗相同。
--align adj：早上 9 點前收錄、自由時報「熱門股》」、工商時報非《》欄目的標題，改對前一交易日。
"""
from __future__ import annotations

import argparse
import json
import re
from bisect import bisect_left
from collections import Counter

import numpy as np
import pandas as pd

from hk_utils import DATA, OUT, ROOT, mask_title

ap = argparse.ArgumentParser()
ap.add_argument("--media", help="只用這一家媒體")
ap.add_argument("--exclude", help="排除這一家媒體（給 01c 合併初始版本鉅亨網用）")
ap.add_argument("--align", choices=("same", "adj"), default="same")
args = ap.parse_args()
if OUT.resolve() == (ROOT / "out").resolve():
    raise SystemExit("請設定 HK_OUT 到另一個資料夾，避免覆寫初始版本的 out/")

MAX_ABS_RET = 0.105
stats: dict = {"media": args.media or "全部（不含 Yahoo）", "align": args.align}
if args.exclude:
    stats["exclude"] = args.exclude

HOST2MEDIA = {
    "udn.com": "聯合新聞網", "ec.ltn.com.tw": "自由時報", "news.ltn.com.tw": "自由時報", "news.cnyes.com": "鉅亨網",
    "finance.ettoday.net": "ETtoday", "www.ettoday.net": "ETtoday", "www.cna.com.tw": "中央社",
    "www.chinatimes.com": "中時", "wantrich.chinatimes.com": "中時", "www.nownews.com": "NOWnews",
    "www.ctee.com.tw": "工商時報", "tw.news.yahoo.com": "Yahoo",
}
# 補宏碁、建碁和多檔個股標題時用的用語條件。當時由資料反推，和 data_prep/filter_titles.py 的原始條件
# 幾乎相同（宏碁、建碁的 1,015 則標題中只有 5 則判斷不同），為了讓結果可重現而保留
FIN = re.compile("股|營收|外資|漲|跌|EPS|獲利|訂單|目標價|法人|毛利|財報|飆")

# ------------------------------------------------------------------ 公司名稱詞典
# 初始版本詞典的「宏碁」「建碁」前面有看不見的 BOM（\ufeff），比對不到標題，這裡去掉
_d = json.load(open(ROOT / "out" / "company_dict.json", encoding="utf-8"))
alias2code = {k.replace("\ufeff", ""): v for k, v in _d["alias2code"].items()}
code_name = {k: v.replace("\ufeff", "") for k, v in _d["code_name"].items()}
BOM_CODES = {v for k, v in _d["alias2code"].items() if "\ufeff" in k}
name_re = re.compile("|".join(re.escape(a) for a in sorted(alias2code, key=len, reverse=True)))


def codes_in(t: str) -> set[str]:
    return {alias2code[m.group(0)] for m in name_re.finditer(t)}


# ------------------------------------------------------------------ 讀標題
_SITE = r"(?:聯合新聞網|Anue鉅亨|鉅亨網|ETtoday|自由時報|自由財經|中央社|NOWnews|中時新聞網|工商時報|Yahoo)"
_SUFFIX = re.compile(r"\s*(?:\||\s-\s).{0,40}" + _SITE + r".*$|\s*\|[^|]{0,12}(?:\.\.\.|…)$|\s+-\s+財經$")


def strip_site(t: str) -> str:
    return _SUFFIX.sub("", t).strip()


coarse = pd.read_csv(DATA / "tw_single_stock_titles_2024_2025.csv", dtype={"股號": str}, encoding="utf-8-sig")
coarse = coarse.rename(columns={"發布日期": "pub", "媒體": "media", "標題": "title", "網址": "url", "收錄時間_台北": "cap"})
coarse = coarse[["pub", "media", "title", "url", "cap"]]
stats["coarse_titles"] = len(coarse)

raw = pd.concat([pd.read_parquet(p) for p in sorted((DATA / "news_titles").glob("*.parquet"))], ignore_index=True)
raw["media"] = raw["url_hostname"].map(HOST2MEDIA)
raw = raw[raw["media"].notna() & ~raw["url"].isin(coarse["url"])]
raw["title"] = [strip_site(t) for t in raw["title"]]
raw = raw[raw["title"].str.contains(FIN) & ~raw["title"].str.contains("速報")]
raw["found"] = [codes_in(t) for t in raw["title"]]
raw["pub"] = raw["publish_date"].astype(str)
raw["cap"] = raw["warc_date"].dt.tz_convert("Asia/Taipei").dt.strftime("%Y-%m-%d %H:%M")

# 補回只含宏碁或建碁的標題（粗篩沿用有 BOM 的詞典，所以一則都沒有）
add = raw[[len(f) == 1 and f <= BOM_CODES for f in raw["found"]]]
stats["bom_titles_added"] = len(add)
news = pd.concat([coarse, add[coarse.columns]], ignore_index=True).sort_values(["pub", "url"]).reset_index(drop=True)
news["id"] = np.arange(1, len(news) + 1)  # 在任何篩選之前編號，各版本的 id 才會一致

# ------------------------------------------------------------------ 標題對應股票（規則同 clean_titles.py）
ratio = json.load(open(DATA / "ratio.json", encoding="utf-8"))
ALWAYS_OK = {k.replace("\ufeff", "") for k in _d["alias2code"] if "\ufeff" in k}
# 也是日常用語的公司名（統一、世界、聯合…）：附股號，或在句首且緊接財經用語，才算是在講這家公司
AMB = ({a for a in alias2code if len(a) == 2 and ratio.get(a, 0) < .25}
       | {"上揚", "材料", "安國", "精英", "新產", "大中", "數字", "神數", "恆大", "光環"}) - ALWAYS_OK
STRONG = re.compile("營收|EPS|法說|漲停|跌停|股價|外資|目標價|每股|配息|股利|獲利|財報|毛利|大漲|大跌|飆|重挫|股東會|自結|訂單|庫藏股|稅後|除息")
BROKER = re.compile("^(石化|投信|證券|證|期貨|期|投顧|投資長|ETF|獅|發票|超商|金獎)")


def resolve(t: str) -> str | None:
    if len(codes_in(t)) != 1:
        return None
    for m in name_re.finditer(t):
        a, rest = m.group(0), t[m.end():]
        code = "8028" if a == "昇陽" and rest[:1] == "半" else alias2code[a]
        if BROKER.match(rest):
            continue
        if a in AMB:
            head = m.start() == 0 or not re.match(r"[一-龥A-Za-z0-9]", t[m.start() - 1])
            if not (code in t or (head and STRONG.search(rest[:10]))):
                continue
        return code
    return None


# 欄目寫法統一成初始版本的〈…〉，03 才會當成中繼資料、不算標題用語
_COL_OPEN = re.compile(r"^([^《》〈〉\s]{2,12})》")       # 自由時報：焦點股》、熱門股》
_COL_BOOK = re.compile(r"^《([^《》〈〉]{2,6})》")          # 中時、工商時報：《半導體》


def unify_column(t: str, media: str) -> str:
    t = _COL_OPEN.sub(r"〈\1〉", t)
    return _COL_BOOK.sub(r"〈\1〉", t) if media in ("中時", "工商時報") else t


# 標題描述的是前一交易日：9 點前就收錄、自由時報「熱門股》」、工商時報非《》欄目
cap_day = news["cap"].str[:10]
news["is_prev"] = ((cap_day < news["pub"]) | ((cap_day == news["pub"]) & (news["cap"].str[11:] < "09:00"))
                   | ((news["media"] == "自由時報") & news["title"].str.contains("熱門股》"))
                   | ((news["media"] == "工商時報") & ~news["title"].str.startswith("《")))

news = news[news["media"] != "Yahoo"]  # 多為轉載，看不出 Yahoo 自己的用語
stats["after_drop_yahoo"] = len(news)
if args.media:
    news = news[news["media"] == args.media]
    raw = raw[raw["media"] == args.media]
if args.exclude:
    news = news[news["media"] != args.exclude]
    raw = raw[raw["media"] != args.exclude]
news = news.copy()
news["code"] = [resolve(t) for t in news["title"]]
df = news[news["code"].notna()].copy()
stats["single_stock_headlines"] = len(df)
n0 = len(df)
df = df[~df["title"].str.contains("權證")]
# 用 Python 的 re，不用 pandas 的 .str.replace：pandas 3 的字串欄位對 \W 不認中文，會把中文字也刪掉，
# 使不同標題被當成重複（少約 1,000 則）
df["_n"] = [re.sub(r"[\W_]+", "", t) for t in df["title"]]
df = df.drop_duplicates(["media", "code", "pub", "_n"]).drop(columns="_n")
stats["warrant_or_same_day_duplicates"] = n0 - len(df)

df["title"] = [unify_column(t, m) for t, m in zip(df["title"], df["media"])]
df["masked"] = [mask_title(t, name_re) for t in df["title"]]
df["column"] = df["title"].str.extract(r"^〈([^〉]+)〉")[0]

# ------------------------------------------------------------------ 股價（收盤除以前一日收盤，未做除權息調整，同初始版本）
px = pd.read_csv(DATA / "prices.csv.gz", dtype={"股號": str})[["股號", "日期", "收", "參考價"]]
if (DATA / "otc_extra.csv").exists():
    ex = pd.read_csv(DATA / "otc_extra.csv", header=None, dtype={0: str},
                     names=["股號", "日期", "開", "高", "低", "收", "spread", "來源"])
    ex = ex[(ex["收"] > 0) & ~ex["股號"].isin(px["股號"])].drop_duplicates(["股號", "日期"])
    ex["參考價"] = ex["收"] - ex["spread"]
    stats["extra_price_stocks"] = int(ex["股號"].nunique())
    px = pd.concat([px, ex[["股號", "日期", "收", "參考價"]]], ignore_index=True)

info = pd.DataFrame(json.load(open(DATA / "finmind_stock_info.json", encoding="utf-8"))["data"])
# 還在興櫃的期間沒有漲跌幅限制，不納入。清單中 emerging 列的日期是該股票在興櫃的最後日期
emerging_until = info[info["type"] == "emerging"].groupby("stock_id")["date"].max()
last_em = px["股號"].map(emerging_until).fillna("")
stats["emerging_price_rows_dropped"] = int((px["日期"] <= last_em).sum())
px = px[px["日期"] > last_em].sort_values(["股號", "日期"]).reset_index(drop=True)

days = sorted(px.loc[px["日期"] >= "2024-01-01", "日期"].unique())
day_no = {d: i for i, d in enumerate(sorted(px["日期"].unique()))}
prev_close = px.groupby("股號")["收"].shift(1)
adjacent = px["日期"].map(day_no) - px.groupby("股號")["日期"].shift(1).map(day_no) == 1
# 前一列不是前一交易日（首日、停牌，或上櫃除權息日被剔除）時改用參考價
px["ret"] = px["收"] / prev_close.where(adjacent, px["參考價"]) - 1
RET = {c: (g["日期"].tolist(), g["ret"].to_numpy()) for c, g in px.groupby("股號")}
stats["stocks_with_prices"] = len(RET)

rec: dict[str, list] = {k: [] for k in ("date", "is_td", "ret_same", "ret_prev", "ret_next", "td_same")}
no_price = 0
for code, pub, is_prev in zip(df["code"], df["pub"], df["is_prev"]):
    day = pub
    if args.align == "adj" and is_prev:
        j = bisect_left(days, pub) - 1
        day = days[j] if j >= 0 else pub
    rec["date"].append(int(pub.replace("-", "")))
    if code not in RET:
        no_price += day in day_no
        for k in ("is_td", "ret_same", "ret_prev", "ret_next", "td_same"):
            rec[k].append(np.nan)
        continue
    d, r = RET[code]
    i = bisect_left(d, day)
    ok = i < len(d) and d[i] == day
    rec["is_td"].append(float(ok))
    rec["ret_same"].append(r[i] if ok else np.nan)
    rec["ret_prev"].append(r[i - 1] if ok and i > 0 else np.nan)
    rec["ret_next"].append(r[i + 1] if ok and i + 1 < len(d) else np.nan)
    rec["td_same"].append(int(day.replace("-", "")) if ok else np.nan)
for k, v in rec.items():
    df[k] = v
stats["trading_day_titles_without_price"] = int(no_price)

# ------------------------------------------------------------------ 其餘欄位與排除旗標
df["name"] = df["code"].map(code_name)
df["year"] = df["date"] // 10000
itype = info[info["type"].isin(["twse", "tpex"])].sort_values("date").drop_duplicates("stock_id", keep="last")
df["mkt"] = df["code"].map(itype.set_index("stock_id")["type"]).map({"twse": "上市", "tpex": "上櫃"})
ind = info[~info["industry_category"].isin(["電子工業", "創新板股票", "化學生技醫療"])].drop_duplicates("stock_id")
# 上市和上櫃對同一類股的寫法不同，合併
SAME_IND = {"其他電子類": "其他電子業", "電子通路類": "電子通路業", "居家生活類": "居家生活", "數位雲端類": "數位雲端", "綠能環保類": "綠能環保",
            "農業科技": "農業科技業", "金融業": "金融保險", "觀光事業": "觀光餐旅", "創新版股票": "其他"}
df["industry"] = df["code"].map(ind.set_index("stock_id")["industry_category"]).replace(SAME_IND)
df["cat"] = "tw_stock"
df["src"], df["out"] = df["media"], 0
df["t"] = pd.to_datetime(df["cap"]).dt.tz_localize("Asia/Taipei").map(lambda x: int(x.timestamp()))
df["hhmm"] = np.nan  # 沒有發布時刻，cap 只是收錄時間
# 03 會把「盤前」排除在殺人指數外（描述的是前一交易日）；adj 已改對日期，不需要排除
df["session"] = np.where(df["is_prev"] & (args.align == "same"), "盤前", "未知")
df["ret_react"], df["td_react"] = np.nan, np.nan

df["is_template"] = df["title"].str.contains("營收速報|鉅亨速報|盤中速報|盤後速報").astype(int)
df["is_ipo"] = df["title"].str.contains(r"掛牌|蜜月|上市首日|上櫃首日|興櫃|轉上市|轉上櫃").astype(int)
# 初始版本規則，另加美股欄目與 ADR（說的不是台股個股當日漲跌）
col = df["column"].fillna("")
df["is_market"] = (col.str.startswith(("台股", "美股")) | df["title"].str.contains("ADR")
                   | df["title"].str.contains(r"[漲跌揚挫升降彈]\D{0,3}\d+(?:\.\d+)?\s*點")).astype(int)

bad = df["ret_same"].abs() > MAX_ABS_RET
stats["ret_same_outliers_dropped"] = int(bad.sum())
df.loc[bad, "ret_same"] = np.nan
for k in ("is_template", "is_ipo", "is_market"):
    stats[k] = int(df[k].sum())
use = df[df["ret_same"].notna() & (df[["is_template", "is_ipo", "is_market"]].sum(axis=1) == 0)]
stats["usable_same_nontemplate"] = len(use)
stats["by_year"] = {int(k): int(v) for k, v in use.groupby("year").size().items()}
stats["by_media_year"] = {m: {int(k): int(v) for k, v in g.groupby("year").size().items()} for m, g in use.groupby("media")}
stats["acer_aopen_usable"] = int(use["code"].isin(BOM_CODES).sum())
stats["stocks"] = int(use["code"].nunique())

cols = ["id", "t", "date", "hhmm", "session", "year", "code", "name", "mkt", "industry", "cat", "out", "src", "media", "column",
        "is_template", "is_ipo", "is_market", "title", "masked", "is_td", "td_same", "td_react", "ret_same", "ret_react",
        "ret_prev", "ret_next", "url"]
df[cols].to_csv(OUT / "dataset.csv", index=False)

# 全部（含多檔個股）標題的遮蔽文字：只供無監督步驟（PAT-tree 詞組、Word2Vec）使用
multi = raw[(raw["media"] != "Yahoo") & (raw["found"].str.len() > 1)]
multi = multi[[any(m.group(0) not in AMB for m in name_re.finditer(t)) for t in multi["title"]]]
stats["multi_stock_titles_for_text"] = len(multi)
mt = pd.DataFrame({"id": -np.arange(1, len(multi) + 1), "year": multi["pub"].str[:4].astype(int).to_numpy(),
                   "masked": [mask_title(unify_column(t, m), name_re) for t, m in zip(multi["title"], multi["media"])]})
pd.concat([df[["id", "year", "masked"]], mt]).to_csv(OUT / "all_titles.csv", index=False)
json.dump(stats, open(OUT / "build_stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(stats, ensure_ascii=False, indent=1))
