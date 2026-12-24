"""計算公司名稱出現在財經標題的比例 → work/ratio.json。用法（在 data_prep/ 執行）：python alias_ratio.py"""
import json,re,collections,duckdb,sqlite3
from multiprocessing import Pool
D=json.load(open("../out/company_dict.json",encoding="utf-8"))["alias2code"]
nr=re.compile("|".join(re.escape(a) for a in sorted(D,key=len,reverse=True)))
S=re.compile("股|營收|法人|外資|漲|跌|EPS|獲利|目標價|財報|毛利|法說|董事會|投信|元大")
def f(t): return [m.group(0) for m in nr.finditer(t)]
if __name__=="__main__":
    T=[r[0] for r in duckdb.sql("select title from 'work/all.parquet' using sample 600000 (reservoir,1)").fetchall()]
    a=collections.Counter();b=collections.Counter()
    with Pool(4) as p:
        for t,x in zip(T,p.imap(f,T,chunksize=5000)):
            for y in set(x): a[y]+=1;b[y]+=bool(S.search(t))
    L=[(y,n,round(b[y]/n,2)) for y,n in a.items() if n>=8 and b[y]/n<.45]
    L.sort(key=lambda z:-z[1]);print(len(a),len(L));print(L[:170])
    json.dump({y:round(b[y]/n,3) for y,n in a.items() if n>=8},open("work/ratio.json","w",encoding="utf-8"),ensure_ascii=False)
