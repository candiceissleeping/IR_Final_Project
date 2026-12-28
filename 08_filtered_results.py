"""步驟 8：用篩選後的資料重算 RQ1（用語強度）、RQ2（檢索與對照表）、RQ3（標題殺人指數），並和篩選前對照。

環境變數：HK_OUT＝篩選前資料集（dataset.csv）；HK_OUT_FILTERED＝篩選後資料集（07 的輸出，須先用它跑過 02）
用語清單沿用 out_latest/lexicon.csv 的 167 個，只重新估計強度，避免清單變動混進前後差異。
"""
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr, ttest_ind

import hk_utils as h
from hk_utils import ROOT, SEED, paired_bootstrap

RAW, FIL = h.OUT, Path(os.environ.get("HK_OUT_FILTERED", ROOT / "out_filtered"))
RES = FIL / "results"
RES.mkdir(exist_ok=True)
rng = np.random.default_rng(SEED)
TERMS = sorted(pd.read_csv(ROOT / "out_latest/lexicon.csv")["term"], key=len, reverse=True)
MIN_N, STRONG, B = 10, 3.0, 2000

# 同一則標題可能同時寫「獲利創新高 股價漲停」。描述營收、獲利的那個子句，用語不算股價用語。
NONPRICE = re.compile("營收|EPS|每股|獲利|純益|淨利|盈餘|業績|毛利|營運|同期|單月|單季|年增|月增|季增|配息|股利|出貨|銷|稅後|財報|目標價|台股|大盤|美股|指數|報價|金價|銅價|油價|運價")
PRICE = re.compile("股價|盤中|早盤|開盤|收盤|終場|尾盤|市值|天價|線|漲停|跌停|亮燈|填息")


def clause_of(title: str, term: str) -> str:
    i = title.find(term)
    if i < 0:
        return ""
    cut = lambda s: re.split(r"[\s　，。！？!?；;…／/：:]", s)
    return cut(title[:i])[-1] + term + cut(title[i + len(term):])[0]


def hits(masked: str, title: str, judged, filtered: bool) -> list[str]:
    out: list[str] = []
    for t in TERMS:
        if t in masked and not any(t in x for x in out):
            out.append(t)
    if filtered:
        def ok(t):
            c = clause_of(title, t)
            return t == judged or not NONPRICE.search(c) or bool(PRICE.search(c))
        out = [t for t in out if ok(t)]
    return out


def load(path: Path, filtered: bool) -> pd.DataFrame:
    h.OUT = path
    d = h.load_dataset("same")
    d = d[d["ret"].notna()].reset_index(drop=True)
    d["r"] = d["ret"] * 100
    lab = pd.read_csv(ROOT / "data_filter/headline_labels.csv").drop_duplicates("key").set_index("key")
    if filtered:
        judged = d["key"].map(lab["term"])
        d["hits"] = [hits(m, t, j, True) if l == "same_day" else [] for m, t, j, l in zip(d["masked"], d["title"], judged, d["term_label"])]
    else:
        d["hits"] = [hits(m, t, None, False) for m, t in zip(d["masked"], d["title"])]
    d["group"] = d["column"].fillna("一般新聞").where(lambda s: s.isin(["一般新聞", "焦點股", "熱門股"]), "其他欄目")
    return d


def lexicon(d: pd.DataFrame) -> pd.DataFrame:
    p0 = (d.loc[d["year"] == 2024, "r"] > 0).mean()
    # 與 03 相同：含該用語（包括它是更長用語的一部分）的標題都算
    sub = {t: [x for x in TERMS if t in x] for t in TERMS}
    inv: dict[str, dict[int, list]] = {t: {2024: [], 2025: []} for t in TERMS}
    for hs, y, r in zip(d["hits"], d["year"], d["r"]):
        for t in {s for x in hs for s in TERMS if s in x}:
            inv[t][y].append(r)
    rows = []
    for t in TERMS:
        a, b = np.array(inv[t][2024]), np.array(inv[t][2025])
        rows.append({"term": t, "n_2024": len(a), "strength_2024": np.median(a) if len(a) else np.nan,
                     "up_2024": (a > 0).mean() if len(a) else np.nan,
                     "p": binomtest(int((a > 0).sum()), len(a), p0).pvalue if len(a) else np.nan,
                     "n_2025": len(b), "strength_2025": np.median(b) if len(b) else np.nan})
    x = pd.DataFrame(rows)
    x["kept"] = x["n_2024"] >= MIN_N
    k = x[x["kept"]].sort_values("p")
    pas = k["p"].to_numpy() <= 0.05 * np.arange(1, len(k) + 1) / len(k)
    n = np.nonzero(pas)[0].max() + 1 if pas.any() else 0
    x["sig"] = x["term"].isin(k["term"].iloc[:n])
    return x


def rq1(x: pd.DataFrame, terms=None) -> dict:
    v = x[x["kept"] & (x["n_2025"] >= MIN_N)]
    if terms is not None:
        v = v[v["term"].isin(terms)]
    return {"terms_kept": int(x["kept"].sum()), "terms_sig": int(x["sig"].sum()), "terms_oos": len(v),
            "spearman": spearmanr(v["strength_2024"], v["strength_2025"]).statistic,
            "same_sign": (np.sign(v["strength_2024"]) == np.sign(v["strength_2025"])).mean(),
            "median_abs_change": (v["strength_2024"] - v["strength_2025"]).abs().median()}


def score(d: pd.DataFrame, x: pd.DataFrame) -> pd.DataFrame:
    s = dict(zip(x.loc[x["kept"], "term"], x.loc[x["kept"], "strength_2024"]))
    best = []
    for hs in d["hits"]:
        hs = [t for t in hs if t in s]
        if not hs:
            best.append((np.nan, None, False)); continue
        b = max(hs, key=lambda t: abs(s[t]))
        best.append((s[b], b, len({np.sign(s[t]) for t in hs if s[t]}) > 1))
    d = d.copy()
    d["s"], d["s_term"], d["mixed"] = zip(*best)
    d["KI"] = d["s"].abs() - np.sign(d["s"]) * d["r"]
    ok = d["s_term"].notna() & ~d["mixed"]
    d.loc[~ok, "KI"] = np.nan
    base = d[ok & (d["year"] == 2024)].groupby("s_term")["KI"].mean()
    d["dKI"] = d["KI"] - d["s_term"].map(base)
    return d


def boot(v):
    v = np.asarray(v, float)
    m = v[rng.integers(0, len(v), (B, len(v)))].mean(1)
    return m, [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def rq3(d: pd.DataFrame, tag: str) -> pd.DataFrame:
    q = d[(d["year"] == 2025) & d["KI"].notna() & (d["s"].abs() >= STRONG)]
    rows, keep = [], {}
    for g in ("全部", "一般新聞", "焦點股", "熱門股"):
        z = q if g == "全部" else q[q["group"] == g]
        v = z["dKI"].dropna()
        m, ci = boot(v)
        keep[g] = (v, m)
        rows.append({"data": tag, "group": g, "n": len(z), "KI": z["KI"].mean(), "dKI": v.mean(), "lo": ci[0], "hi": ci[1],
                     "wrong_dir": (np.sign(z["s"]) != np.sign(z["r"])).mean()})
    for g in ("焦點股", "熱門股"):
        a, b = keep["一般新聞"], keep[g]
        dif = a[1] - b[1]
        rows.append({"data": tag, "group": f"一般新聞−{g}", "n": len(a[0]) + len(b[0]), "dKI": a[0].mean() - b[0].mean(),
                     "lo": np.percentile(dif, 2.5), "hi": np.percentile(dif, 97.5), "p": min(1, 3 * ttest_ind(a[0], b[0], equal_var=False).pvalue)})
    return pd.DataFrame(rows)


raw, fil = load(RAW, False), load(FIL, True)
xr, xf = lexicon(raw), lexicon(fil)
common = set(xf.loc[xf["kept"] & (xf["n_2025"] >= MIN_N), "term"])
summ = {"n_raw": raw["year"].value_counts().to_dict(), "n_filtered": fil["year"].value_counts().to_dict(),
        "rq1_raw": rq1(xr), "rq1_raw_common_terms": rq1(xr, common), "rq1_filtered": rq1(xf)}
xr.merge(xf, on="term", suffixes=("_raw", "_filtered")).to_csv(RES / "rq1_lexicon_before_after.csv", index=False)
raw, fil = score(raw, xr), score(fil, xf)
t3 = pd.concat([rq3(raw, "篩選前"), rq3(fil, "篩選後")])
t3.to_csv(RES / "rq3_before_after.csv", index=False)
# 各媒體（只看強烈用語）
q = fil[(fil["year"] == 2025) & fil["KI"].notna() & (fil["s"].abs() >= STRONG)]
if "media" in q:
    q.groupby(["media", "group"])["dKI"].agg(["size", "mean"]).reset_index().to_csv(RES / "rq3_by_media.csv", index=False)
print(json.dumps(summ, ensure_ascii=False, indent=1, default=float))
print(t3.round(2).to_string(index=False))

# ---------------------------------------------------------------- RQ3 敏感度：換幾種算法，看結論會不會變
def drop_limit(d):
    """拿掉漲停、跌停、亮燈類用語（漲跌幅上限約 10%，落差本來就小）。"""
    d = d.copy()
    d.loc[d["s_term"].fillna("").str.contains("停|亮燈"), ["KI", "dKI"]] = np.nan
    return d


sens = pd.concat([rq3(score(load(FIL, True), xr), "只篩標題，強度沿用篩選前"), rq3(drop_limit(raw), "篩選前，去掉漲跌停用語"), rq3(drop_limit(fil), "篩選後，去掉漲跌停用語")])
sens.to_csv(RES / "rq3_sensitivity.csv", index=False)
print(sens.round(2).to_string(index=False))

# ---------------------------------------------------------------- RQ2
npz = FIL / "retrieval_est_same.npz"
if npz.exists():
    z = np.load(npz)
    sel = json.load(open(FIL / "retrieval_kof_same.json"))["selected"]
    p = fil.set_index("id").reindex(z["qry_id"])
    a, e = z["qry_ret"] * 100, z["est__" + sel] * 100
    s_new = p["s"].fillna(0).to_numpy()
    s_old = raw.set_index("id")["s"].reindex(z["qry_id"]).fillna(0).to_numpy()   # 未篩選：看到用語就查表
    has, had = p["s_term"].notna().to_numpy(), raw.set_index("id")["s_term"].reindex(z["qry_id"]).notna().to_numpy()
    est = {"零值基準": np.zeros_like(a), "檢索法": e, "對照表法（未篩選）": s_old, "對照表法（篩選後）": s_new, "混合法（篩選後對照表，否則檢索）": np.where(has, s_new, e)}
    subs = {"全部": np.ones(len(a), bool), "用語描述當日股價": has, "字面有用語但不是描述當日股價": had & ~has, "沒有用語": ~had & ~has}
    rows = [{"subset": k, "n": int(m.sum()), "method": n, "MAE": np.abs(v[m] - a[m]).mean()} for k, m in subs.items() for n, v in est.items()]
    r2 = pd.DataFrame(rows).pivot(index=["subset", "n"], columns="method", values="MAE")[list(est)]
    r2.to_csv(RES / "rq2_subsets.csv")
    con = []
    for k, x, y in (("全部", "檢索法", "零值基準"), ("全部", "對照表法（篩選後）", "對照表法（未篩選）"), ("全部", "對照表法（篩選後）", "檢索法"),
                    ("用語描述當日股價", "檢索法", "對照表法（篩選後）"), ("字面有用語但不是描述當日股價", "檢索法", "零值基準"),
                    ("字面有用語但不是描述當日股價", "對照表法（未篩選）", "零值基準"), ("沒有用語", "檢索法", "零值基準"), ("全部", "混合法（篩選後對照表，否則檢索）", "對照表法（篩選後）")):
        m = subs[k]
        dd, lo, hi = paired_bootstrap(np.abs(est[x][m] - a[m]), np.abs(est[y][m] - a[m]))
        con.append({"subset": k, "A": x, "B": y, "A_minus_B": dd, "lo": lo, "hi": hi})
    pd.DataFrame(con).to_csv(RES / "rq2_contrasts.csv", index=False)
    summ["rq2_selected"] = sel
    print(sel); print(r2.round(3).to_string()); print(pd.DataFrame(con).round(3).to_string(index=False))
json.dump(summ, open(RES / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
