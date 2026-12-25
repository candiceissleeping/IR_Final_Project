"""步驟 1c：把初始版本鉅亨網資料（01 的輸出）和其他媒體（01b --exclude 鉅亨網 的輸出）合併。

鉅亨網的標題、漲跌幅與時段都照 01 的結果，不做更動；只加上其他媒體的列。

用法：
  HK_OUT=out_checks/cnyes_fixed python 01_build_dataset.py
  HK_OUT=out_checks/other_media python 01b_build_dataset_multi.py --exclude 鉅亨網
  HK_OUT=out_latest             python 01c_merge_media.py out_checks/cnyes_fixed out_checks/other_media
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from hk_utils import OUT, ROOT

if OUT.resolve() == (ROOT / "out").resolve():
    raise SystemExit("請設定 HK_OUT 到另一個資料夾，避免覆寫初始版本的 out/")
orig, other = (ROOT / d for d in sys.argv[1:3])
read = lambda p: pd.read_csv(p, dtype={"code": str}, low_memory=False)
a, b = read(orig / "dataset.csv"), read(other / "dataset.csv")
assert "鉅亨網" not in set(b["media"]), "其他媒體的資料不應包含鉅亨網"
a["media"] = "鉅亨網"
# 兩邊的類股寫法不同，統一用初始版本（證交所）的寫法
ind = a.dropna(subset=["industry"]).drop_duplicates("code").set_index("code")["industry"]
b["industry"] = b["code"].map(ind).fillna(b["industry"])
SHIFT = 10**9  # 避免兩邊的 id 重複
b["id"] += SHIFT
df = pd.concat([a, b], ignore_index=True)
assert df["id"].is_unique
df.to_csv(OUT / "dataset.csv", index=False)

ta, tb = pd.read_csv(orig / "all_titles.csv"), pd.read_csv(other / "all_titles.csv")
tb["id"] += SHIFT
pd.concat([ta, tb], ignore_index=True).to_csv(OUT / "all_titles.csv", index=False)

use = df[df["ret_same"].notna() & (df[["is_template", "is_ipo", "is_market"]].sum(axis=1) == 0)]
stats = {"rows": len(df), "usable_same_nontemplate": len(use), "stocks": int(use["code"].nunique()),
         "by_media_year": {m: {int(k): int(v) for k, v in g.groupby("year").size().items()} for m, g in use.groupby("media")}}
json.dump(stats, open(OUT / "build_stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(stats, ensure_ascii=False, indent=1))
