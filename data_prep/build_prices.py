"""統一股價格式 → prices.csv（股號,日期,開,高,低,收,參考價,來源）。要換來源，只要產生同樣欄位的檔案即可。
用法：python build_prices.py stock.db otc.csv prices.csv"""
import sys,csv,sqlite3
db,otc,dst=sys.argv[1:4];c=sqlite3.connect(db)
ex={(a,b):r for a,b,r in c.execute("select 股號,日期,除權息參考價 from 除權息 where 日期>='2023-12-15'")}
ex.update({(a,b):r for a,b,r in c.execute("select 股號,日期,恢復買賣參考價 from 股本變動 where 日期>='2023-12-15'")})
n=0
with open(dst,"w",newline="") as f:
    w=csv.writer(f);w.writerow(["股號","日期","開","高","低","收","參考價","來源"]);prev={}
    for s,d,o,h,l,k in c.execute("select 股號,日期,開盤價,最高價,最低價,收盤價 from 日頻 where 日期 between '2023-12-15' and '2025-12-31' order by 股號,日期"):
        if not k: continue
        ref=ex.get((s,d)) or prev.get(s)
        if ref and d>="2024-01-01": w.writerow([s,d,o,h,l,k,ref,"TWSE(stock-db)"]);n+=1
        prev[s]=k
    last={};drop=0
    for s,d,o,h,l,k,sp,src in csv.reader(open(otc)):
        k=float(k)
        if k<=0: continue
        pk=last.get(s);last[s]=k
        if d<"2024-01-01" or pk is None: continue
        if float(sp)==0 and abs(k-pk)>1e-6: drop+=1;continue   # 除權息日 FinMind 的 spread 記為 0，參考價不明，剔除
        w.writerow([s,d,o,h,l,k,round(k-float(sp),4),src]);n+=1   # FinMind 的 spread 是對參考價的漲跌
print("股價列數",n,"剔除參考價不明",drop)
