"""步驟 8：用篩選後的資料重算 RQ1（用語強度）、RQ2（檢索與對照表）、RQ3（標題殺人指數），並和篩選前對照。

環境變數：HK_OUT＝篩選前資料集（dataset.csv）；HK_OUT_FILTERED＝篩選後資料集（07 的輸出，須先用它跑過 02）
用語清單沿用 out_latest/lexicon.csv 的 167 個，只重新估計強度，避免清單變動混進前後差異。
"""
import json

import numpy as np
import pandas as pd

from filter_utils import FIL, MIN_N, RAW, RES, STRONG, lexicon, load, rq1, rq3, score
from hk_utils import paired_bootstrap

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
