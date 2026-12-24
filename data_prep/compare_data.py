"""比較重做的資料和 zip 的資料。用法：python data_prep/compare_data.py 重做的data資料夾 [zip的data資料夾，預設 data/]"""
import hashlib,json,sys
from pathlib import Path
import pandas as pd
from paths import ROOT
A=Path(sys.argv[1]);B=Path(sys.argv[2]) if len(sys.argv)>2 else ROOT/"data"
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def show(name,a,b,va=None,vb=None):
    """a、b：兩邊的鍵集合；va、vb：鍵 → 內容"""
    k=a&b;s=f"{name}：重做 {len(a):,}，zip {len(b):,}，共同 {len(k):,}，只在重做 {len(a-b):,}，只在 zip {len(b-a):,}"
    if va is not None: s+=f"；共同部分內容不同 {sum(va[x]!=vb[x] for x in k):,}"
    print("  "+s)
def tsv(p): return [l.replace("\ufeff","").split("\t") for l in p.read_text(encoding="utf-8").rstrip("\n").split("\n")]
def pair(f):
    a,b=A/f,B/f;print(f"{f}：{'位元組完全相同' if sha(a)==sha(b) else '不完全相同'}");return a,b

a,b=pair("news_titles/titles_2024_2025.parquet");a,b=[pd.read_parquet(x).set_index("url").title.to_dict() for x in(a,b)];show("標題",set(a),set(b),a,b)
a,b=pair("tw_single_stock_titles_2024_2025.csv");a,b=[{r[5-1]:tuple(r) for r in pd.read_csv(x,dtype=str,encoding="utf-8-sig").values} for x in(a,b)];show("單一個股標題",set(a),set(b),a,b)
a,b=pair("ratio.json");a,b=[json.load(open(x,encoding="utf-8")) for x in(a,b)];show("公司名稱",set(a),set(b),a,b)
print("  平均差距",round(sum(abs(a[x]-b[x]) for x in set(a)&set(b))/len(set(a)&set(b)),3))
for f,kw in(("prices.csv.gz",{}),("otc_extra.csv",{"header":None})):
    a,b=pair(f);d=[pd.read_csv(x,dtype=str,**kw) for x in(a,b)]
    a,b=[{(r[0],r[1]):tuple(r) for r in x.values} for x in d];show("股票×日期",set(a),set(b),a,b);show("股票",{x[0] for x in a},{x[0] for x in b})
a,b=pair("finmind_stock_info.json");a,b=[{(x["stock_id"],x["industry_category"],x["type"],x["stock_name"]) for x in json.load(open(y,encoding="utf-8"))["data"]} for y in(a,b)];show("股票清單",a,b)
a,b=pair("hk_news.tsv");a,b=[{r[0]:(r[1],r[5],r[6]) for r in tsv(x)} for x in(a,b)];show("新聞",set(a),set(b),a,b)
for i,n in enumerate(("發布時間","個股標註","標題")): print("    "+n+"不同",sum(a[x][i]!=b[x][i] for x in set(a)&set(b)))
a,b=pair("hk_prices.csv");a,b=[{(r[0],d):c for r in tsv(x) for d,c in zip(r[3].split(","),r[4].split(","))} for x in(a,b)];show("股票×日期",set(a),set(b),a,b);show("股票",{x[0] for x in a},{x[0] for x in b})
