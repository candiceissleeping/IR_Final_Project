"""步驟 4：產生簡報與報告用圖表（out/fig_*.png）。

配色：漲向＝橘、跌向＝藍（色盲友善的一組；不用紅綠），基準線＝灰。
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

from hk_utils import OUT

for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams.update({
    "font.family": [f for f in ("Noto Sans CJK TC", "Noto Sans CJK JP", "Microsoft JhengHei", "DejaVu Sans")
                    if f in {x.name for x in font_manager.fontManager.ttflist}],
    "font.size": 20, "axes.unicode_minus": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#8A8F94", "axes.labelcolor": "#4A5560", "xtick.color": "#4A5560", "ytick.color": "#1F2A33",
    "axes.grid": True, "grid.color": "#DDD8CE", "grid.linewidth": 1, "axes.axisbelow": True,
    "figure.dpi": 72, "savefig.dpi": 144, "savefig.transparent": True,
})
UP, DOWN, GREY, INK = "#f47230", "#257de0", "#9AA0A6", "#1F2A33"


def fig(w: int, h: int):
    return plt.subplots(figsize=(w / 72, h / 72))


def save(name: str):
    plt.savefig(OUT / f"{name}.png", bbox_inches=None)
    plt.close()


# ------------------------------------------------------------------ F1 詞彙—漲跌幅對照表
lex = pd.read_csv(OUT / "lexicon.csv").sort_values("strength_pct")
# 被更長詞組完全包含且強度相同者不重複畫（如「價漲」之於「股價漲」）
show = lex[~lex["term"].isin(["漲停創", "價漲", "站上所有均線", "月新高", "新高價", "量衝"])]
if len(show) > 40:   # 多家媒體版選出的用語太多，只畫 2024 年最常見的漲向 19 個、跌向 8 個
    show = pd.concat([g.nlargest(n, "n_2024") for g, n in ((show[show["strength_pct"] > 0], 19), (show[show["strength_pct"] < 0], 8))]).sort_values("strength_pct")
f, ax = fig(735, 600 if len(show) < 27 else 760)
y = np.arange(len(show))
col = [UP if v > 0 else DOWN for v in show["strength_pct"]]
ax.barh(y, show["strength_pct"], color=col, height=0.66)
ax.hlines(y, show["q25_pct"], show["q75_pct"], color=INK, lw=1.5, alpha=0.55)
ax.set_yticks(y, show["term"], fontsize=20)
ax.axvline(0, color="#8A8F94", lw=1.5)
ax.set_xlabel("當日漲跌幅中位數（%）", fontsize=20)
ax.set_xlim(-11, 11)
ax.grid(axis="y", visible=False)
ax.tick_params(axis="x", labelsize=20)
plt.subplots_adjust(left=0.27, right=0.98, top=0.995, bottom=0.12)
save("fig_lexicon")

# ------------------------------------------------------------------ F2 樣本外驗證
v = lex[lex["n_2025"] >= 10]
f, ax = fig(560, 560)
ax.plot([-11, 11], [-11, 11], color=GREY, lw=2, ls="--")
ax.scatter(v["strength_pct"], v["median_2025_pct"], s=80, c=[UP if x > 0 else DOWN for x in v["strength_pct"]],
           edgecolor="white", linewidth=2, zorder=3)
for t, dx, dy in (("漲停", -3.6, -0.5), ("跌停", 0.6, -0.4), ("飆漲", -3.7, 0.0), ("新高", 0.8, -1.0), ("飆股", 0.7, -0.6)):
    r = v[v["term"] == t]
    if len(r):
        ax.annotate(t, (r["strength_pct"].iloc[0] + dx, r["median_2025_pct"].iloc[0] + dy), fontsize=20, color=INK)
ax.set_xlabel("用語強度（2024 年中位數，%）", fontsize=20)
ax.set_ylabel("2025 年實際中位數（%）", fontsize=20)
ax.set_xlim(-11, 11)
ax.set_ylim(-11, 11)
ax.tick_params(labelsize=20)
plt.subplots_adjust(left=0.2, right=0.97, top=0.98, bottom=0.16)
save("fig_oos")

# ------------------------------------------------------------------ F3 檢索：各模型 MAE（全部 vs 含漲跌用語）
sub = pd.read_csv(OUT / "retrieval_subsets.csv")
kof = json.load(open(OUT / "retrieval_kof_same.json"))
order = [("TF-IDF|jieba", "TF-IDF"), ("BM25|jieba", "BM25"), ("LM-Dirichlet|jieba", "LM-Dirichlet"), ("LM-JM|jieba", "LM-JM"),
         ("LSA|jieba", "LSA"), ("Word2Vec|jieba", "Word2Vec"), ("BM25+W2V(RRF)|jieba", "BM25+W2V"), ("BM25-RIW|jieba", "BM25-RIW")]
f, axes = plt.subplots(1, 2, figsize=(1220 / 72, 500 / 72), sharey=False)
for ax, sname, title in zip(axes, ("全部", "含漲跌用語"), ("全部查詢", "含漲跌用語的查詢")):
    vals = []
    for name, lab in order:
        k = kof["k_of"][kof["name2model"][name]]
        r = sub[(sub["name"] == name) & (sub["subset"] == sname) & (sub["k"] == k)].iloc[0]
        vals.append(r["MAE"])
    base = sub[(sub["subset"] == sname)]["MAE_lib_mean"].iloc[0]
    n = int(sub[(sub["subset"] == sname)]["n"].iloc[0])
    x = np.arange(len(order))
    ax.bar(x, vals, color=DOWN, width=0.62)
    ax.axhline(base, color=GREY, lw=2.5, ls="--")
    ax.text(len(order) - 0.45, base, f"全庫平均基準 {base:.2f}", va="bottom", ha="right", fontsize=20, color="#4A5560")
    for xi, vv in zip(x, vals):
        ax.text(xi, vv + base * 0.012, f"{vv:.2f}", ha="center", va="bottom", fontsize=20, color=INK)
    ax.set_xticks(x, [o[1].replace("LM-Dirichlet", "LM-Dir").replace("Word2Vec", "W2V").replace("BM25+W2V", "RRF").replace("BM25-RIW", "RIW") for o in order], fontsize=18)
    ax.set_ylim(0, base * 1.2)
    ax.set_title(f"{title}（n={n:,}）", fontsize=22, color=INK, loc="left", pad=14)
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="y", labelsize=20)
axes[0].set_ylabel("MAE（百分點）", fontsize=20)
plt.subplots_adjust(left=0.075, right=0.995, top=0.88, bottom=0.1, wspace=0.14)
save("fig_retrieval_mae")

# ------------------------------------------------------------------ F4 k 的影響
te = pd.read_csv(OUT / "retrieval_test_same.csv")
f, ax = fig(560, 410)
for name, lab, c, ls in (("BM25|jieba", "BM25", DOWN, "-"), ("Word2Vec|jieba", "Word2Vec", UP, "-"), ("random", "隨機抽取", GREY, "--")):
    d = te[te["name"] == name].sort_values("k")
    ax.plot(d["k"], d["MAE"], color=c, lw=3, ls=ls, marker="o", ms=8, label=lab)
ax.legend(frameon=False, fontsize=20, loc="upper right")
ax.set_xscale("log")
ax.set_xticks([1, 3, 5, 10, 20, 50, 100], ["1", "3", "5", "10", "20", "50", "100"])
ax.set_xlabel("取最相似的 k 則標題", fontsize=20)
ax.set_ylabel("MAE（百分點）", fontsize=20)
ax.tick_params(labelsize=20)
plt.subplots_adjust(left=0.17, right=0.97, top=0.97, bottom=0.2)
save("fig_k")

# ------------------------------------------------------------------ F5 時間方向檢驗
td = pd.read_csv(OUT / "time_direction.csv")
HAS_TIME = td["session"].isin(["盤中", "盤後"]).any()   # 多家媒體版（01b）沒有發布時刻，略過時段圖
if HAS_TIME:
    d = td[td["direction"] == "漲向用語"].set_index("session").reindex(["盤前", "盤中", "盤後"])
    f, ax = fig(840, 580)
    x = np.arange(3)
    w = 0.26
    for i, (colname, lab, c) in enumerate((("prev_med", "前一交易日", "#B9C0C7"), ("same_med", "發布當日", UP), ("next_med", "次一交易日", "#6F7780"))):
        ax.bar(x + (i - 1) * w, d[colname], width=w * 0.92, color=c, label=lab)
        for xi, vv in zip(x + (i - 1) * w, d[colname]):
            ax.text(xi, vv + 0.15, f"{vv:.1f}", ha="center", va="bottom", fontsize=20, color=INK)
    ax.set_xticks(x, [f"{s}發布\n(n={int(n)})" for s, n in zip(d.index, d["n"])], fontsize=20)
    ax.set_ylabel("漲跌幅中位數（%）", fontsize=20)
    ax.legend(frameon=False, fontsize=20, loc="upper right")
    ax.grid(axis="x", visible=False)
    ax.tick_params(axis="y", labelsize=20)
    ax.set_ylim(0, max(d[["prev_med", "same_med", "next_med"]].max()) * 1.18)
    plt.subplots_adjust(left=0.12, right=0.98, top=0.97, bottom=0.2)
    save("fig_time")

# ------------------------------------------------------------------ F6 殺人指數：依欄目／發布時段、類股（強烈用語）
gc = pd.read_csv(OUT / "ki_strong_by_column.csv")
gc["group"] = gc["group"].replace({"（無）": "一般新聞（無欄目）", "焦點股": "〈焦點股〉欄目"})
gs = pd.read_csv(OUT / "ki_strong_by_session.csv")
gs["group"] = gs["group"] + "發布"
if HAS_TIME:
    left, left_title = pd.concat([gs.sort_values("KI_dir_mean"), gc.sort_values("KI_dir_mean")]), "依發布時段與欄目"
else:
    gm = pd.read_csv(OUT / "ki_strong_by_media.csv")
    left, left_title = pd.concat([gm.sort_values("KI_dir_mean"), gc.sort_values("KI_dir_mean")]), "依媒體與欄目"
right = pd.read_csv(OUT / "ki_strong_by_industry.csv").sort_values("KI_dir_mean")
right = right[right["group"] != "（無）"]
f, axes = plt.subplots(1, 2, figsize=(1196 / 72, (460 if HAS_TIME else 110 + 34 * max(len(left), len(right))) / 72))
for ax, g, title in zip(axes, (left, right), (left_title, "依類股")):
    y = np.arange(len(g))
    ax.hlines(y, g["ci_lo"], g["ci_hi"], color=UP, lw=4, alpha=0.45)
    ax.scatter(g["KI_dir_mean"], y, s=130, color=UP, edgecolor="white", linewidth=2, zorder=3)
    ax.axvline(0, color="#8A8F94", lw=1.5)
    ax.set_yticks(y, [f"{a}（{int(n)}）" for a, n in zip(g["group"], g["n"])], fontsize=20)
    ax.set_title(title, fontsize=22, loc="left", color=INK, pad=12)
    ax.set_xlabel("殺人指數平均（百分點）", fontsize=20)
    ax.tick_params(axis="x", labelsize=20)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.6, len(g) - 0.4)
    ax.set_xlim(*((-0.2, 3.9) if HAS_TIME else (min(0, left["ci_lo"].min(), right["ci_lo"].min()) - 0.2, max(left["ci_hi"].max(), right["ci_hi"].max()) + 0.2)))
plt.subplots_adjust(left=0.215, right=0.99, top=0.88, bottom=0.2, wspace=0.62)
if not HAS_TIME:
    f.set_layout_engine("constrained")
save("fig_ki_groups")
print("figures done")
