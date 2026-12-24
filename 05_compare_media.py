"""步驟 5：比較初始版本（out/）和最新版本（out_latest/），並彙整 out_checks/ 的檢查。

需先跑完各組的 02 same → 03。輸出：
  out_latest/  compare_*.csv、fig_cmp_*.png
  out_checks/public_media/  compare_ki_by_media.csv、compare_retrieval_by_media.csv、compare_library_*.csv
02 的逐則檔案（*.npz、dataset.csv）不在 repo 內；沒有重跑的組別會略過需要這些檔案的比較，保留原結果。
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from scipy.stats import spearmanr

from hk_utils import ROOT, SEED, metrics, paired_bootstrap

DST = ROOT / "out_latest"
PUBLIC = "out_checks/public_media"
RUNS = {"初始版本": "out", "鉅亨網重抓": "out_checks/cnyes_rerun", "鉅亨網重抓（修正）": "out_checks/cnyes_fixed", "最新版本": "out_latest",
        "公開資料集鉅亨網": "out_checks/public_cnyes", "公開資料集多家媒體": PUBLIC, "公開資料集多家媒體（改對日期）": "out_checks/public_media_adj"}
MODELS = ("BM25|jieba", "LM-Dirichlet|bigram")
MAIN = "LM-Dirichlet|bigram"


def boot_mean(x, rng, n: int = 2000) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    m = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)])
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ------------------------------------------------------------------ 1. 整體比較
rows = []
for lab, d in RUNS.items():
    p = ROOT / d
    r = pd.read_csv(p / "retrieval_main_same.csv").set_index("name")
    s = json.load(open(p / "lexicon_summary.json", encoding="utf-8"))
    meta = json.load(open(p / "retrieval_meta_same.json", encoding="utf-8"))
    base = r.at["lib_mean", "MAE"]
    row = {"run": lab, "n_lib": meta["n_lib"], "n_qry": meta["n_qry"], "abs_ret_mean": meta["qry_ret_abs_mean_pct"], "MAE_lib_mean": base}
    for m in MODELS:
        row |= {f"MAE_{m}": r.at[m, "MAE"], f"improve%_{m}": (1 - r.at[m, "MAE"] / base) * 100, f"DirAcc_{m}": r.at[m, "DirAcc"], f"P@10_{m}": r.at[m, "P@10"]}
    row |= {"best_model": r["MAE"].idxmin(), "best_MAE": r["MAE"].min(), "DirAcc_lib_mean": r.at["lib_mean", "DirAcc"], "P@10_random": r.at["random", "P@10"],
            "n_terms": s["n_selected"], "n_terms_down": s["n_selected_down"], "oos_terms": s["oos_terms"], "oos_spearman": s["oos_spearman_strength"], "oos_sign": s["oos_sign_agreement"],
            "KI_strong_n": s["n_strong_2025"], "KI_strong_mean": s["strong_KI_dir_mean"], "KI_strong_lo": s["strong_KI_dir_ci"][0],
            "KI_strong_hi": s["strong_KI_dir_ci"][1], "KI_strong_median": s["strong_KI_dir_median"], "KI_strong_wrong_dir": s["strong_share_wrong_direction"],
            "KI_dir_all_mean": s["KI_dir_mean"], "KI_abs_all_mean": s["KI_abs_mean"]}
    rows.append(row)
cmp = pd.DataFrame(rows).set_index("run")
cmp.T.to_csv(DST / "compare_overall.csv")


# ------------------------------------------------------------------ 2. 各媒體的檢索結果（多家媒體文件庫，2025 年查詢）
def load(d: str):
    z = np.load(ROOT / d / "retrieval_tops_same.npz")
    k = json.load(open(ROOT / d / "retrieval_kof_same.json"))
    return z, k["k_of"][k["name2model"][MAIN]]


def compare_retrieval(multi: str, single: str) -> None:
    dst = ROOT / multi
    z, k = load(multi)
    media = pd.read_csv(dst / "dataset.csv", usecols=["id", "media"]).set_index("id")["media"]
    lib, act, top = z["lib_ret"], z["qry_ret"], z["top__" + MAIN]
    est, q_media = lib[top[:, :k]].mean(axis=1), media.reindex(z["qry_id"]).to_numpy()
    rows = []
    for m in ["全部", *pd.Series(q_media).value_counts().index]:
        q = np.ones(len(act), bool) if m == "全部" else q_media == m
        d, lo, hi = paired_bootstrap(np.abs(est[q] - act[q]) * 100, np.abs(lib.mean() - act[q]) * 100)
        rows.append({"media": m, "n": int(q.sum()), "MAE_lib_mean": np.abs(lib.mean() - act[q]).mean() * 100, **metrics(est[q], act[q], top[q], lib),
                     "DirAcc_always_up": float((act[q][act[q] != 0] > 0).mean()), "MAE_minus_lib_mean": d, "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(rows).to_csv(dst / "compare_retrieval_by_media.csv", index=False)

    # -------------------------------------------------------------- 3. 同一批鉅亨網 2025 查詢：單一文件庫 vs 多家媒體文件庫
    zc, kc = load(single)
    pos = pd.Series(np.arange(len(z["qry_id"])), index=z["qry_id"]).reindex(zc["qry_id"])
    assert pos.notna().all(), "鉅亨網查詢應全部包含在多家媒體查詢中"
    pos = pos.to_numpy(int)
    assert np.allclose(zc["qry_ret"], act[pos])
    rows, errs = [], {}
    for lab, t, L, kk in (("鉅亨網文件庫", zc["top__" + MAIN], zc["lib_ret"], kc), ("多家媒體文件庫", top[pos], lib, k)):
        e = L[t[:, :kk]].mean(axis=1)
        errs[lab] = np.abs(e - act[pos]) * 100
        rows.append({"library": lab, "n_lib": len(L), "n_qry": len(pos), "k": kk, **metrics(e, act[pos], t, L)})
    d, lo, hi = paired_bootstrap(errs["多家媒體文件庫"], errs["鉅亨網文件庫"])
    rows.append({"library": "差（多家媒體－鉅亨網）", "MAE": d, "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(rows).to_csv(dst / "compare_library_cnyes_queries.csv", index=False)

    # 換模型是否得到同樣的結論（各模型用自己在 dev 選出的 k）
    rows = []
    for name in ("LM-Dirichlet|bigram", "LM-Dirichlet|jieba", "BM25|bigram", "BM25|jieba", "TF-IDF|bigram", "Word2Vec|jieba", "BM25+W2V(RRF)|jieba"):
        e = []
        for d, sel in ((multi, pos), (single, slice(None))):
            zz = np.load(ROOT / d / "retrieval_tops_same.npz")
            kj = json.load(open(ROOT / d / "retrieval_kof_same.json"))
            e.append(np.abs(zz["lib_ret"][zz["top__" + name][sel][:, :kj["k_of"][kj["name2model"][name]]]].mean(axis=1) - act[pos]) * 100)
        d, lo, hi = paired_bootstrap(e[0], e[1])
        rows.append({"model": name, "MAE_鉅亨網文件庫": e[1].mean(), "MAE_多家媒體文件庫": e[0].mean(), "diff": d, "ci_lo": lo, "ci_hi": hi})
    pd.DataFrame(rows).to_csv(dst / "compare_library_by_model.csv", index=False)


def have_details(*dirs: str) -> bool:
    return all((ROOT / d / f).exists() for d in dirs for f in ("retrieval_tops_same.npz", "dataset.csv", "ki_headlines_2025.csv"))


HAS_PUBLIC = have_details(PUBLIC, "out_checks/public_cnyes")
if HAS_PUBLIC:
    compare_retrieval(PUBLIC, "out_checks/public_cnyes")
compare_retrieval("out_latest", "out_checks/cnyes_fixed")

# ------------------------------------------------------------------ 4. 用語強度
lx = {l: pd.read_csv(ROOT / d / "lexicon.csv").set_index("term") for l, d in RUNS.items()}
t = pd.DataFrame({f"{a}_{l}": lx[l][c] for l in RUNS for a, c in (("強度", "strength_pct"), ("n2024", "n_2024"))})
t.sort_values("強度_最新版本", ascending=False).to_csv(DST / "compare_lexicon.csv")
both = t[["強度_初始版本", "強度_最新版本"]].dropna()
rho = spearmanr(both.iloc[:, 0], both.iloc[:, 1]).statistic

# ------------------------------------------------------------------ 5. 各媒體的殺人指數（強烈用語）
def ki_by_media(dst) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)  # 每組各自固定，略過其他組時結果也相同
    h = pd.read_csv(dst / "ki_headlines_2025.csv")
    media = pd.read_csv(dst / "dataset.csv", usecols=["id", "media"]).set_index("id")["media"]
    h["media"] = media.reindex(h["id"]).to_numpy()
    h["同號"] = np.sign(h["s_pct"]) == np.sign(h["r_pct"])
    h = h[h["s_pct"].abs() >= 3]
    rows = []
    for m, g in h.groupby("media"):
        if len(g) < 10:
            continue
        a, b = boot_mean(g["KI_dir"], rng), boot_mean(g["KI_abs"], rng)
        rows.append({"media": m, "n": len(g), "KI_dir": g["KI_dir"].mean(), "dir_lo": a[0], "dir_hi": a[1], "KI_dir_median": g["KI_dir"].median(),
                     "KI_abs": g["KI_abs"].mean(), "abs_lo": b[0], "abs_hi": b[1], "s_abs_mean": g["s_pct"].abs().mean(), "wrong_dir_share": 1 - g["同號"].mean()})
        # 欄目（焦點股、熱門股…）專講當日行情，落差本來就小；各媒體欄目比例不同，另列只看一般新聞的結果
        nc = g[g["column"].isna()]
        c = boot_mean(nc["KI_dir"], rng) if len(nc) >= 10 else (np.nan, np.nan)
        rows[-1] |= {"column_share": 1 - len(nc) / len(g), "n_nocol": len(nc), "KI_dir_nocol": nc["KI_dir"].mean() if len(nc) >= 10 else np.nan,
                     "nocol_lo": c[0], "nocol_hi": c[1]}
    ki = pd.DataFrame(rows).sort_values("KI_dir")
    ki.to_csv(dst / "compare_ki_by_media.csv", index=False)
    return ki


if HAS_PUBLIC:
    ki_by_media(ROOT / PUBLIC)
ki = ki_by_media(DST)

# ------------------------------------------------------------------ 圖
for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f:
        font_manager.fontManager.addfont(f)
have = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams.update({
    "font.family": [f for f in ("Noto Sans CJK TC", "Noto Sans CJK JP", "Microsoft JhengHei", "DejaVu Sans") if f in have],
    "font.size": 18, "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#8A8F94", "axes.labelcolor": "#4A5560", "xtick.color": "#4A5560", "ytick.color": "#1F2A33",
    "axes.grid": True, "grid.color": "#DDD8CE", "grid.linewidth": 1, "axes.axisbelow": True, "figure.dpi": 72, "savefig.dpi": 144,
    "savefig.facecolor": "white"})
UP, DOWN, GREY, INK = "#f47230", "#257de0", "#9AA0A6", "#1F2A33"

# F1 MAE：基準 vs 檢索
main = cmp.loc[["初始版本", "鉅亨網重抓（修正）", "最新版本"]]
f, ax = plt.subplots(figsize=(13, 6), layout="constrained")
x = np.arange(len(main))
for i, (c, lab, col) in enumerate((("MAE_lib_mean", "全庫平均基準", GREY), (f"MAE_{MAIN}", "檢索（LM-Dirichlet, bigram）", DOWN))):
    b = ax.bar(x + (i - .5) * .36, main[c], width=.34, color=col, label=lab)
    ax.bar_label(b, fmt="%.2f", padding=3, color=INK)
ax.set_xticks(x, [f"{r}\n（{n:,} 則查詢）" for r, n in zip(main.index, main["n_qry"])])
ax.set_ylabel("MAE（百分點，越低越好）")
ax.set_ylim(0, main["MAE_lib_mean"].max() * 1.25)
ax.grid(axis="x", visible=False)
ax.legend(frameon=False, loc="upper right", ncols=2)
plt.savefig(DST / "fig_cmp_mae.png")
plt.close()

# F2 各媒體殺人指數
f, axes = plt.subplots(1, 2, figsize=(14, 1.6 + .62 * len(ki)), sharey=True, layout="constrained")
y = np.arange(len(ki))
for ax, c, lo, hi, title in ((axes[0], "KI_dir", "dir_lo", "dir_hi", "KI_dir，全部強烈用語標題"), (axes[1], "KI_dir_nocol", "nocol_lo", "nocol_hi", "KI_dir，只看一般新聞（無欄目）")):
    ax.hlines(y, ki[lo], ki[hi], color=UP, lw=4, alpha=.45)
    ax.scatter(ki[c], y, s=120, color=UP, edgecolor="white", linewidth=2, zorder=3)
    ax.axvline(0, color="#8A8F94", lw=1.5)
    ax.set_yticks(y, ki["media"])
    for yi, v, n in zip(y, ki[c], ki["n" if c == "KI_dir" else "n_nocol"]):
        if np.isfinite(v):
            ax.text(v, yi + .16, f"n={n}", ha="center", va="bottom", fontsize=15, color="#4A5560")
    ax.set_ylim(-.5, len(ki) - .3)
    ax.set_title(title, loc="left", color=INK, fontsize=20)
    ax.set_xlabel("平均落差（百分點，線段為 95% 信賴區間）")
    ax.grid(axis="y", visible=False)
plt.savefig(DST / "fig_cmp_ki_media.png")
plt.close()

# F3 用語強度：初始版本 vs 最新版本
f, ax = plt.subplots(figsize=(8, 8), layout="constrained")
ax.plot([-11, 11], [-11, 11], color=GREY, lw=2, ls="--")
ax.scatter(both.iloc[:, 0], both.iloc[:, 1], s=80, c=[UP if v > 0 else DOWN for v in both.iloc[:, 0]], edgecolor="white", linewidth=2, zorder=3)
for term, off in {"漲停": (-46, 8), "跌停": (10, -16), "飆漲": (-46, 8), "大漲": (-46, 8), "新高": (-46, 8), "上漲": (10, -16)}.items():
    if term in both.index:
        ax.annotate(term, both.loc[term], xytext=off, textcoords="offset points", color=INK)
ax.set(xlabel="初始版本的用語強度（%）", ylabel="最新版本的用語強度（%）", xlim=(-11, 11), ylim=(-11, 11))
ax.set_title(f"共同用語 {len(both)} 個，等級相關 {rho:.2f}", loc="left", fontsize=20, color=INK)
plt.savefig(DST / "fig_cmp_lexicon.png")
plt.close()

pd.set_option("display.width", 220)
print(cmp.T.to_string())
for n in ("compare_retrieval_by_media", "compare_library_cnyes_queries", "compare_ki_by_media"):
    print(f"\n[{n}]\n" + pd.read_csv(DST / f"{n}.csv").round(3).to_string(index=False))
print(f"\n共同用語 {len(both)}，rho={rho:.3f}\n" + t.round(2).sort_values("強度_最新版本", ascending=False).to_string())
