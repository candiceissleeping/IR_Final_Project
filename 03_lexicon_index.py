"""步驟 3：詞彙—漲跌幅對照表、標題殺人指數、時間方向檢驗、檢索子集分析。

(1) 候選詞組：PAT-tree 式擷取（只用 2024 年標題文字；欄目標籤〈…〉視為中繼資料，不算標題用語），
    再保留帶有漲跌「方向」的詞組（DIR_CHARS / DIR_SUBSTR），排除與股價描述無關的一般詞，
    以及本身沒有方向的幅度詞（如「半根停板」「爆量」同時出現在漲與跌的標題）
(2) 篩選（參考 Ke, Kelly & Xiu, 2019 的 screening）：
      k_j = 含詞 j 的標題數；f_j = 其中上漲的比例
      保留 k_j >= KAPPA 且 f_j 顯著偏離基準上漲比例者（二項檢定，BH 校正 FDR 5%）
(3) 用語強度 s_j = 2024 年含詞 j 之標題的漲跌幅中位數
(4) 以 2025 年資料做樣本外驗證
(5) 標題殺人指數：
      以標題所含用語中 |s_j| 最大者為用語強度 s
      KI_abs = |s| - |r|                （proposal 原定義，皆取絕對值）
      KI_dir = |s| - sign(s) * r        （方向版：朝標題所說方向實際走了多少）
      KI_adj = KI_dir - 該用語在 2024 年的平均 KI_dir
    強度取中位數、落差取平均，而漲停類用語的分布左偏又有 10% 上限，所以 KI_dir 的平均在
    2024 年（訂出強度的同一批資料）本來就是正的。KI_adj 扣掉這個算法造成的部分，
    只留下 2025 年比 2024 年多出來的落差。
(6) 檢索子集分析：檢索、對照表、常數基準（猜 0、全庫中位數、全庫平均）與混合法的比較
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr

from hk_utils import OUT, SEED, load_all_titles, load_dataset, paired_bootstrap
from pat import extract_terms

KAPPA = 10
FDR = 0.05
# 帶方向的字元與子字串（候選詞組須至少含其一）
DIR_CHARS = set("漲跌升降揚挫飆噴衝攻崩殺摜彈瀉摔")
DIR_SUBSTR = ("新高", "新低", "創高", "創低", "走高", "走低", "站上", "跌破", "突破", "翻紅", "翻黑", "收紅", "收黑", "亮燈")


def is_directional(t: str) -> bool:
    return bool(DIR_CHARS & set(t)) or any(x in t for x in DIR_SUBSTR)
rng = np.random.default_rng(SEED)

# 欄目標籤已在 load_dataset 移除；ret 為描述對齊後的漲跌幅（盤前發布者對應前一交易日）
df = load_dataset("same")
text_2024 = load_all_titles().query("year == 2024")["masked"].tolist()

d24 = df[(df["year"] == 2024) & df["ret"].notna()].reset_index(drop=True)
d25 = df[(df["year"] == 2025) & df["ret"].notna()].reset_index(drop=True)
p0 = float((d24["ret"] > 0).mean())
summary: dict = {"n_2024": len(d24), "n_2025": len(d25), "base_up_share_2024": p0,
                 "base_up_share_2025": float((d25["ret"] > 0).mean()),
                 "abs_ret_mean_2024_pct": float(d24["ret"].abs().mean() * 100),
                 "abs_ret_mean_2025_pct": float(d25["ret"].abs().mean() * 100)}

# ------------------------------------------------------------------ (1) 候選詞組
cands_all = extract_terms(text_2024, min_freq=KAPPA)
cands = {t: f for t, f in cands_all.items() if is_directional(t)}
summary["n_candidates_pat"] = len(cands_all)
summary["n_candidates_seeded"] = len(cands)

# ------------------------------------------------------------------ (2)(3) 篩選與強度
rows = []
m24 = d24["masked"].tolist()
r24 = d24["ret"].to_numpy()
m25 = d25["masked"].tolist()
r25 = d25["ret"].to_numpy()
for term in cands:
    hit = np.fromiter((term in s for s in m24), dtype=bool, count=len(m24))
    k = int(hit.sum())
    if k < KAPPA:
        continue
    rr = r24[hit]
    up = int((rr > 0).sum())
    pv = binomtest(up, k, p0).pvalue
    hit25 = np.fromiter((term in s for s in m25), dtype=bool, count=len(m25))
    rr25 = r25[hit25]
    rows.append({"term": term, "n_2024": k, "up_share": up / k, "p": pv,
                 "median_pct": float(np.median(rr) * 100), "mean_pct": float(rr.mean() * 100),
                 "q25_pct": float(np.percentile(rr, 25) * 100), "q75_pct": float(np.percentile(rr, 75) * 100),
                 "n_2025": int(hit25.sum()),
                 "median_2025_pct": float(np.median(rr25) * 100) if len(rr25) else np.nan,
                 "up_share_2025": float((rr25 > 0).mean()) if len(rr25) else np.nan})
lex = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
# Benjamini–Hochberg
m = len(lex)
lex["rank"] = np.arange(1, m + 1)
passed = lex["p"] <= FDR * lex["rank"] / m
cut = lex.loc[passed, "rank"].max() if passed.any() else 0
lex["selected"] = lex["rank"] <= cut
lex["direction"] = np.where(lex["up_share"] > p0, "漲", "跌")
summary["n_tested"] = m
summary["n_selected"] = int(lex["selected"].sum())
summary["n_selected_up"] = int((lex["selected"] & (lex["direction"] == "漲")).sum())
summary["n_selected_down"] = int((lex["selected"] & (lex["direction"] == "跌")).sum())
lex.drop(columns="rank").to_csv(OUT / "lexicon_all_terms.csv", index=False)
sel = lex[lex["selected"]].copy()
sel["strength_pct"] = sel["median_pct"]
sel.sort_values("strength_pct", ascending=False).to_csv(OUT / "lexicon.csv", index=False)

# ------------------------------------------------------------------ (4) 樣本外驗證
v = sel[sel["n_2025"] >= 10]
summary["oos_terms"] = int(len(v))
summary["oos_spearman_strength"] = float(spearmanr(v["strength_pct"], v["median_2025_pct"]).statistic)
summary["oos_pearson_strength"] = float(np.corrcoef(v["strength_pct"], v["median_2025_pct"])[0, 1])
summary["oos_sign_agreement"] = float((np.sign(v["strength_pct"]) == np.sign(v["median_2025_pct"])).mean())

# ------------------------------------------------------------------ (5) 標題殺人指數
strength = dict(zip(sel["term"], sel["strength_pct"]))
terms_sorted = sorted(strength, key=len, reverse=True)


def strongest(s: str):
    """回傳 (用語強度, 用語, 是否漲跌用語並存)。

    先取「最長比對」：被更長的已比對詞組包含者不重複計算（「漲停」不與「亮燈漲停」重複）。
    若同一標題同時有漲向與跌向用語，方向無法判定，標記為 mixed，不計入殺人指數。
    """
    hits: list[str] = []
    for t in terms_sorted:
        if t in s and not any(t in h for h in hits):
            hits.append(t)
    if not hits:
        return 0.0, None, False
    signs = {np.sign(strength[t]) for t in hits if strength[t] != 0}
    bt = max(hits, key=lambda t: abs(strength[t]))
    return strength[bt], bt, len(signs) > 1


for d in (d24, d25):
    st = [strongest(s) for s in d["masked"]]
    d["s_pct"] = [x[0] for x in st]
    d["s_term"] = [x[1] for x in st]
    d["mixed"] = [x[2] for x in st]
    d["r_pct"] = d["ret"] * 100
    has = d["s_term"].notna()
    d["KI_abs"] = np.where(has, d["s_pct"].abs() - d["r_pct"].abs(), np.nan)
    d["KI_dir"] = np.where(has, d["s_pct"].abs() - np.sign(d["s_pct"]) * d["r_pct"], np.nan)

summary["n_2025_mixed_direction"] = int(d25["mixed"].sum())
k24 = d24[d24["s_term"].notna() & ~d24["mixed"]].copy()
k25 = d25[d25["s_term"].notna() & ~d25["mixed"]].copy()
# 對照組：每個用語在 2024 年（訂出強度的同一批資料）的平均 KI_dir
# （某個用語在 2024 年沒有當過標題裡最強的用語時，改用所有含該用語的 2024 年標題：|中位數| − 方向 × 平均）
fallback = pd.Series((sel["strength_pct"].abs() - np.sign(sel["strength_pct"]) * sel["mean_pct"]).to_numpy(), index=sel["term"])
base_term = k24.groupby("s_term")["KI_dir"].mean().reindex(fallback.index).fillna(fallback)
for k in (k24, k25):
    k["KI_adj"] = k["KI_dir"] - k["s_term"].map(base_term)
summary["n_2025_with_term"] = int(len(k25))
summary["share_2025_with_term"] = float(len(k25) / len(d25))
summary["KI_dir_mean"] = float(k25["KI_dir"].mean())
summary["KI_dir_median"] = float(k25["KI_dir"].median())
summary["KI_dir_mean_2024"] = float(k24["KI_dir"].mean())
summary["KI_adj_mean"] = float(k25["KI_adj"].mean())
summary["KI_abs_mean"] = float(k25["KI_abs"].mean())
summary["KI_abs_median"] = float(k25["KI_abs"].median())
summary["KI_dir_abs_corr"] = float(np.corrcoef(k25["KI_dir"], k25["KI_abs"])[0, 1])
summary["share_wrong_direction"] = float((np.sign(k25["s_pct"]) != np.sign(k25["r_pct"])).mean())
summary["share_KI_dir_positive"] = float((k25["KI_dir"] > 0).mean())
# 只看強烈用語（|s| >= 3%）
below_half = lambda g: float((np.sign(g["s_pct"]) * g["r_pct"] < g["s_pct"].abs() / 2).mean())
wrong_dir = lambda g: float((np.sign(g["s_pct"]) != np.sign(g["r_pct"])).mean())
k24s, strong = k24[k24["s_pct"].abs() >= 3], k25[k25["s_pct"].abs() >= 3]
summary["n_strong_2025"] = int(len(strong))
summary["n_strong_2024"] = int(len(k24s))
summary["strong_KI_dir_mean"] = float(strong["KI_dir"].mean()) if len(strong) else None
summary["strong_KI_dir_mean_2024"] = float(k24s["KI_dir"].mean()) if len(k24s) else None
summary["strong_KI_dir_median_2024"] = float(k24s["KI_dir"].median()) if len(k24s) else None
summary["strong_KI_adj_mean"] = float(strong["KI_adj"].mean()) if len(strong) else None
summary["strong_KI_adj_median"] = float(strong["KI_adj"].median()) if len(strong) else None
summary["strong_share_below_half"] = below_half(strong) if len(strong) else None
summary["strong_share_wrong_direction"] = wrong_dir(strong) if len(strong) else None
summary["strong_share_below_half_2024"] = below_half(k24s) if len(k24s) else None
summary["strong_share_wrong_direction_2024"] = wrong_dir(k24s) if len(k24s) else None


def adj_ci(a24: pd.DataFrame, a25: pd.DataFrame, n: int = 2000) -> tuple[float, float]:
    """KI_adj 平均的 95% 信賴區間：2024 年（對照組）與 2025 年各自重抽，兩邊的抽樣誤差都算進去。"""
    terms = {t: i for i, t in enumerate(base_term.index)}
    t24, v24 = a24["s_term"].map(terms).to_numpy(), a24["KI_dir"].to_numpy()
    t25, v25 = a25["s_term"].map(terms).to_numpy(), a25["KI_dir"].to_numpy()
    base0 = base_term.to_numpy()
    out = np.empty(n)
    for b in range(n):
        i24, i25 = rng.integers(0, len(v24), len(v24)), rng.integers(0, len(v25), len(v25))
        cnt = np.bincount(t24[i24], minlength=len(terms))
        base = np.where(cnt > 0, np.bincount(t24[i24], v24[i24], len(terms)) / np.maximum(cnt, 1), base0)
        out[b] = (v25[i25] - base[t25[i25]]).mean()
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def boot_ci(x: np.ndarray, n: int = 2000):
    x = np.asarray(x, dtype=float)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    mm = x[idx].mean(axis=1)
    return float(np.percentile(mm, 2.5)), float(np.percentile(mm, 97.5))


def group_table(col: str, data: pd.DataFrame, min_n: int = 30) -> pd.DataFrame:
    out = []
    g_all = data.copy()
    g_all[col] = g_all[col].fillna("（無）")
    for key, g in g_all.groupby(col, observed=True):
        if len(g) < min_n:
            continue
        lo, hi = boot_ci(g["KI_dir"].to_numpy())
        out.append({"group": key, "n": len(g), "KI_dir_mean": g["KI_dir"].mean(), "ci_lo": lo, "ci_hi": hi,
                    "KI_adj_mean": g["KI_adj"].mean(), "adj_lo": (c := boot_ci(g["KI_adj"].to_numpy()))[0], "adj_hi": c[1],
                    "KI_abs_mean": g["KI_abs"].mean(), "s_abs_mean": g["s_pct"].abs().mean(), "r_abs_mean": g["r_pct"].abs().mean(),
                    "wrong_dir_share": (np.sign(g["s_pct"]) != np.sign(g["r_pct"])).mean()})
    return pd.DataFrame(out).sort_values("KI_dir_mean", ascending=False)


k25["month"] = (k25["date"] // 100).astype(str)
k25s = k25[k25["s_pct"].abs() >= 3].copy()   # 強烈用語（|s| >= 3%）
group_cols = ["column", "industry", "session", "mkt", "month", "s_term", "cat"]
if "media" in k25:   # 多家媒體版（01b）才有；放最後，不影響初始版本的 bootstrap 亂數順序
    group_cols.append("media")
for col in group_cols:
    group_table(col, k25).to_csv(OUT / f"ki_by_{col}.csv", index=False)
    group_table(col, k25s, min_n=25).to_csv(OUT / f"ki_strong_by_{col}.csv", index=False)
lo, hi = boot_ci(k25s["KI_dir"].to_numpy())
summary["strong_KI_dir_ci"] = [lo, hi]
summary["strong_KI_dir_ci_2024"] = list(boot_ci(k24s["KI_dir"].to_numpy()))
summary["strong_KI_adj_ci"] = list(adj_ci(k24s, k25s))
summary["strong_KI_dir_median"] = float(k25s["KI_dir"].median())
summary["strong_s_abs_mean"] = float(k25s["s_pct"].abs().mean())
summary["strong_r_dir_mean"] = float((np.sign(k25s["s_pct"]) * k25s["r_pct"]).mean())
k25[["id", "date", "session", "name", "industry", "column", "title", "s_term", "s_pct", "r_pct", "KI_dir", "KI_adj", "KI_abs"]] \
    .sort_values("KI_dir", ascending=False).to_csv(OUT / "ki_headlines_2025.csv", index=False)

# ------------------------------------------------------------------ 時間方向檢驗
# 標題含「漲」向用語時，前一日／當日／次日的漲跌幅中位數（依發布時段）
td = df[df["is_td"] == 1].copy()
td["s_pct"] = [0.0 if (x := strongest(s))[2] else x[0] for s in td["masked"]]
rows = []
for direction, mask in (("漲向用語", td["s_pct"] >= 1), ("跌向用語", td["s_pct"] <= -1), ("無用語", td["s_pct"] == 0)):
    for sess, g in td[mask].groupby("session", observed=True):
        rows.append({"direction": direction, "session": sess, "n": len(g),
                     "prev_med": g["ret_prev"].median() * 100, "same_med": g["ret_same"].median() * 100,
                     "next_med": g["ret_next"].median() * 100, "react_med": g["ret_react"].median() * 100,
                     "same_up": (g["ret_same"] > 0).mean(), "next_up": (g["ret_next"] > 0).mean()})
pd.DataFrame(rows).to_csv(OUT / "time_direction.csv", index=False)

# ------------------------------------------------------------------ (6) 檢索子集分析
# 檢索到底有沒有幫助，要和最簡單的猜法比：猜 0、猜全庫中位數、猜全庫平均。
# 混合法用的檢索設定是 02 在 dev 選出的（retrieval_kof 的 selected），不看 2025 年的結果。
try:
    z = np.load(OUT / "retrieval_est_same.npz")
    sel_name = json.load(open(OUT / "retrieval_kof_same.json"))["selected"]
    qry_ret, qry_id = z["qry_ret"], z["qry_id"]
    lib_mean, lib_median = float(z["lib_mean"]), float(z["lib_median"])
    q25 = d25.set_index("id").reindex(qry_id)
    has_term = q25["s_term"].notna().to_numpy()
    s_of = q25["s_pct"].fillna(0).to_numpy() / 100
    subsets = (("全部", np.ones_like(has_term)), ("含漲跌用語", has_term), ("不含漲跌用語", ~has_term), ("含強烈用語", np.abs(s_of) >= 0.03))
    const = lambda v: np.full(len(qry_ret), v)
    est_sel = z["est__" + sel_name]
    methods = {key[5:]: (z[key], "檢索") for key in z.files if key.startswith("est__")}
    methods |= {key[7:] + "@10": (z[key], "檢索（k=10）") for key in z.files if key.startswith("est10__")}
    methods |= {"猜 0": (const(0.0), "基準"), "全庫中位數": (const(lib_median), "基準"), "全庫平均": (const(lib_mean), "基準"),
                "對照表，否則猜 0": (np.where(has_term, s_of, 0.0), "對照表"),
                "對照表，否則全庫中位數": (np.where(has_term, s_of, lib_median), "對照表"),
                "對照表，否則全庫平均": (np.where(has_term, s_of, lib_mean), "對照表"),
                "混合法（對照表，否則檢索）": (np.where(has_term, s_of, est_sel), "混合")}
    rows = []
    for name, (e_all, kind) in methods.items():
        for sub, msk in subsets:
            e, a = e_all[msk], qry_ret[msk]
            nz = a != 0
            rows.append({"name": name, "kind": kind, "selected": int(name == sel_name), "subset": sub, "n": int(msk.sum()),
                         "MAE": float(np.abs(e - a).mean() * 100), "MAE_zero": float(np.abs(a).mean() * 100),
                         "MAE_lib_median": float(np.abs(lib_median - a).mean() * 100), "MAE_lib_mean": float(np.abs(lib_mean - a).mean() * 100),
                         "DirAcc": float((np.sign(e[nz]) == np.sign(a[nz])).mean()), "DirAcc_always_up": float((a[nz] > 0).mean()),
                         "Spearman": float(spearmanr(e, a).statistic) if np.std(e) > 0 else np.nan})
    pd.DataFrame(rows).to_csv(OUT / "retrieval_subsets.csv", index=False)

    # 關鍵比較的差距與 95% 信賴區間（成對 bootstrap；負值代表前者誤差較小）
    err = lambda name: np.abs(methods[name][0] - qry_ret) * 100
    pairs = [("全部", sel_name, "猜 0"), ("全部", sel_name, "全庫中位數"), ("全部", sel_name, "全庫平均"),
             ("不含漲跌用語", sel_name, "猜 0"), ("含漲跌用語", sel_name, "猜 0"), ("含漲跌用語", sel_name, "對照表，否則猜 0"),
             ("含漲跌用語", sel_name + "@10", "對照表，否則猜 0"),
             ("全部", "對照表，否則猜 0", "猜 0"), ("全部", "混合法（對照表，否則檢索）", "對照表，否則猜 0"),
             ("全部", "混合法（對照表，否則檢索）", "猜 0")]
    msk_of = dict(subsets)
    con = []
    for sub, a, b in pairs:
        m = msk_of[sub]
        d, lo, hi = paired_bootstrap(err(a)[m], err(b)[m])
        con.append({"subset": sub, "n": int(m.sum()), "A": a, "B": b, "MAE_A": err(a)[m].mean(), "MAE_B": err(b)[m].mean(), "A_minus_B": d, "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(con).to_csv(OUT / "retrieval_contrasts.csv", index=False)
    print(pd.DataFrame(con).round(3).to_string(index=False))
except FileNotFoundError:
    print("（尚未執行 02_retrieval.py，略過檢索子集分析）")

json.dump(summary, open(OUT / "lexicon_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(summary, ensure_ascii=False, indent=1))
print(sel.sort_values("strength_pct", ascending=False)[["term", "n_2024", "up_share", "strength_pct", "n_2025", "median_2025_pct"]].head(25).to_string(index=False))
print(sel.sort_values("strength_pct")[["term", "n_2024", "up_share", "strength_pct", "n_2025", "median_2025_pct"]].head(15).to_string(index=False))
