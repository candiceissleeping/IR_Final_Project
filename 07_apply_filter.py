"""步驟 7：套用標題篩選，產生篩選後的資料集。

輸入：$HK_OUT/dataset.csv、all_titles.csv（01／01b／01c 的輸出）
      data_filter/company_blacklist.csv  公司名稱撞名清單
      data_filter/headline_labels.csv    含漲跌用語標題的描述對象（不含標題文字，以 key 對應）
輸出：$HK_OUT_FILTERED/dataset.csv、all_titles.csv（預設 out_filtered/）

做兩件事：
1. 刪除認錯公司的標題（例：「諾基亞」被當成基亞、「全台高溫」被當成全台）。
2. 加上 term_label 欄。只有 same_day 的標題，其漲跌用語才算數；其他標題保留，但視為不含漲跌用語。
"""
import hashlib
import os
import re
import shutil
from pathlib import Path

import pandas as pd

from hk_utils import OUT, ROOT

DST = Path(os.environ.get("HK_OUT_FILTERED", ROOT / "out_filtered"))
DST.mkdir(exist_ok=True)

d = pd.read_csv(OUT / "dataset.csv", dtype={"code": str}, low_memory=False)
bl = {r["name"]: re.compile(r["wrong_context"]) for _, r in pd.read_csv(ROOT / "data_filter/company_blacklist.csv").iterrows()}


def wrong_company(name, title) -> bool:
    """把撞名的字串拿掉後，標題裡已經沒有公司名稱，就是認錯公司。"""
    n = str(name).replace("*", "").replace("-KY", "")
    return n in bl and n not in bl[n].sub("■", str(title))


def key(media, t, code, title) -> str:
    return hashlib.sha1(f"{media}|{int(t)}|{code}|{title}".encode()).hexdigest()[:16]


bad = pd.Series([wrong_company(a, b) for a, b in zip(d["name"], d["title"])], index=d.index)
media = d["media"] if "media" in d else pd.Series("鉅亨網", index=d.index)
d["key"] = [key(m, t, c, s) for m, t, c, s in zip(media, d["t"], d["code"], d["title"])]
lab = pd.read_csv(ROOT / "data_filter/headline_labels.csv").drop_duplicates("key").set_index("key")
d["term_label"] = d["key"].map(lab["label"])
print(f"原始 {len(d):,} 則；認錯公司刪除 {bad.sum():,} 則；標籤檔 {len(lab):,} 筆，對到 {d['key'].isin(lab.index).sum():,} 筆")
d = d[~bad]
print(d["term_label"].value_counts().to_string())
d.to_csv(DST / "dataset.csv", index=False)
shutil.copy(OUT / "all_titles.csv", DST / "all_titles.csv")
