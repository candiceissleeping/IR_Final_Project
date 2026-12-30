"""步驟 9：把意思相同的用語合併成 16 類，重算 RQ1、RQ2、RQ3，並和未合併的用語對照。

順序：07 先逐則判定標題在講什麼，只留描述該股當日股價的標題；這裡才合併用語。
  1. 分類：依 data_filter/term_groups.csv。去掉主詞（股價）、時間（盤中）、連接字（逾、近），只看核心用語；
     含漲停、跌停、亮燈的優先歸到漲跌停類，所以「飆漲停」是漲停，不是飆漲。
  2. 還沒發生：用語前面緊接「挑戰、逼近、叩關」等字，表示價位還沒到。逼近漲停改到「觸及或逼近漲停」，
     挑戰新高和逼近跌停則不計入。
  3. 一則標題寫了漲停或跌停，就只算漲跌停類，避免拉高同一則裡其他用語的強度。

環境變數：HK_OUT＝篩選前資料集；HK_OUT_FILTERED＝篩選後資料集（07 的輸出；要算檢索法須先用它跑過 02）
"""
import json
import re

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

from filter_utils import FIL, MIN_N, RES, lexicon, load, rq3, score
from hk_utils import ROOT, paired_bootstrap

TOUCH = "觸及或逼近漲停"
LIMIT = {"漲停", TOUCH, "跌停"}
tab = pd.read_csv(ROOT / "data_filter/term_groups.csv")
GROUP = dict(zip(tab["term"], tab["group"]))
NAMES = [g for g in tab["group"].drop_duplicates() if g != "不計入"]

# 提示字和用語之間最多隔 6 個字，且不能跨過標點、空白，也不能跨過「創」「元」（例：逼近10元創新高，新高已經發生）
# 「有望受惠爆量漲停」的有望是修飾受惠，不算
CUE = r"(?:挑戰|逼近|直逼|叩關|拚|拼|有望|可望|蓄勢|差一?點|只差|上看)(?!受惠)[^\s，。！？!?；;…／/：:、創元]{0,6}?"
NOT_YET = {"漲停": ("漲停|亮燈", TOUCH), "跌停": ("跌停", None), "新高": ("新高|創高|天價", None)}


def to_groups(hits: list[str], title: str) -> list[str]:
    s = {GROUP[t] for t in hits} - {"不計入"}
    if TOUCH in s:
        s -= {"漲停"}
    s = s & LIMIT or s
    out = set()
    for g in s:
        if g in NOT_YET:
            word, new = NOT_YET[g]
            rest, n = re.subn(f"{CUE}(?:{word})", "", title)
            if n and not re.search(word, rest):   # 標題裡沒有另一個已經發生的同類用語
                g = new
        if g:
            out.add(g)
    return sorted(out)


def strengths(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for g in NAMES:
        m = d["hits"].map(lambda x: g in x)
        a, b = d.loc[m & (d["year"] == 2024), "r"], d.loc[m & (d["year"] == 2025), "r"]
        rows.append({"term": g, "n_2024": len(a), "strength_2024": a.median(), "q1_2024": a.quantile(.25), "q3_2024": a.quantile(.75),
                     "n_2025": len(b), "strength_2025": b.median(), "kept": len(a) >= MIN_N})
    return pd.DataFrame(rows)


def consistency(d: pd.DataFrame) -> pd.DataFrame:
    """2024 年同一類裡，含某個用語的標題和其他標題，漲跌幅有沒有差（Mann-Whitney，BH 校正）。"""
    rows = []
    for g in NAMES:
        z = d[(d["year"] == 2024) & d["hits"].map(lambda x: g in x)]
        for t in tab.loc[tab["group"] == g, "term"]:
            i = z["terms"].map(lambda x: t in x)
            if i.sum() >= MIN_N and (~i).sum() >= MIN_N:
                rows.append({"group": g, "term": t, "n": int(i.sum()), "median": z.loc[i, "r"].median(), "median_rest": z.loc[~i, "r"].median(),
                             "p": mannwhitneyu(z.loc[i, "r"], z.loc[~i, "r"]).pvalue})
    x = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
    ok = np.nonzero(x["p"].to_numpy() <= 0.05 * np.arange(1, len(x) + 1) / len(x))[0]
    x["differs"] = x.index <= (ok.max() if len(ok) else -1)
    return x


fil = load(FIL, True)
xt = lexicon(fil)                       # 未合併的用語
mer = fil.rename(columns={"hits": "terms"})
mer["hits"] = [to_groups(h, t) for h, t in zip(mer["terms"], mer["title"])]
xg = strengths(mer)
con = consistency(mer)
xg.to_csv(RES / "merged_strength.csv", index=False)
con.to_csv(RES / "merged_consistency.csv", index=False)

v = xg[xg["kept"] & (xg["n_2025"] >= MIN_N)]
summ = {"groups": len(NAMES), "groups_oos": len(v), "spearman": spearmanr(v["strength_2024"], v["strength_2025"]).statistic,
        "same_sign": float((np.sign(v["strength_2024"]) == np.sign(v["strength_2025"])).mean()),
        "terms_tested": len(con), "terms_differ": con.loc[con["differs"], "term"].tolist()}

# 改判的標題（含標題文字，只留在本機，供組員檢查）
old = [sorted(({GROUP[t] for t in h} & LIMIT) or ({GROUP[t] for t in h} - {"不計入"})) for h in mer["terms"]]
old = [[g for g in o if not (g == "漲停" and TOUCH in o)] for o in old]
chg = [o != n for o, n in zip(old, mer["hits"])]
rev = mer.loc[chg, ["date", "media", "title"]].assign(before=["、".join(o) for o, c in zip(old, chg) if c], after=["、".join(x) or "不計入" for x in mer.loc[chg, "hits"]])
rev.to_csv(FIL / "merge_review_titles.csv", index=False, encoding="utf-8-sig")
summ["not_yet"] = rev.groupby(["before", "after"]).size().rename("n").reset_index().to_dict("records")

term, mer = score(fil, xt), score(mer, xg)
nolim = mer.copy()
nolim.loc[nolim["s_term"].isin(LIMIT), ["KI", "dKI"]] = np.nan
t3 = pd.concat([rq3(term, "未合併"), rq3(mer, "合併"), rq3(nolim, "合併，去掉漲跌停類")])
t3.to_csv(RES / "merged_rq3.csv", index=False)

print(xg.round(2).to_string(index=False)); print(con.head(5).round(4).to_string(index=False)); print(t3.round(2).to_string(index=False))

npz = FIL / "retrieval_est_same.npz"
if npz.exists():
    z = np.load(npz)
    sel = json.load(open(FIL / "retrieval_kof_same.json"))["selected"]
    a, ids = z["qry_ret"] * 100, z["qry_id"]
    s1, s2 = (d.set_index("id")["s"].reindex(ids) for d in (term, mer))
    est = {"檢索法": z["est__" + sel] * 100, "對照表（未合併）": s1.fillna(0).to_numpy(), "對照表（合併）": s2.fillna(0).to_numpy()}
    subs = {"全部": np.ones(len(a), bool), "用語描述當日股價": (s1.notna() | s2.notna()).to_numpy()}
    rows = [{"subset": k, "n": int(m.sum()), **{n: np.abs(e[m] - a[m]).mean() for n, e in est.items()}} for k, m in subs.items()]
    for r, m in zip(rows, subs.values()):
        r["合併−未合併"], r["lo"], r["hi"] = paired_bootstrap(np.abs(est["對照表（合併）"][m] - a[m]), np.abs(est["對照表（未合併）"][m] - a[m]))
    r2 = pd.DataFrame(rows)
    r2.to_csv(RES / "merged_rq2.csv", index=False)
    print(r2.round(3).to_string(index=False))
json.dump(summ, open(RES / "merged_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
print(json.dumps(summ, ensure_ascii=False, indent=1, default=float))
