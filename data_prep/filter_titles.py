"""合併 work/m/*.parquet，並粗篩出單一個股標題。用法（在 data_prep/ 執行）：python filter_titles.py
輸出：work/all.parquet、work/tw_single_stock_titles_2024_2025.csv、work/titles_2024_2025.parquet"""
import json,re,collections,duckdb,csv,glob,os,zipfile
D=json.load(open("../out/company_dict.json",encoding="utf-8"))["alias2code"]
nr=re.compile("|".join(re.escape(a) for a in sorted(D,key=len,reverse=True)))
FIN=re.compile("股|營收|法人|外資|漲|跌|飆|EPS|ＥＰＳ|獲利|訂單|目標價|財報|毛利|概念")
N=[("聯合新聞網","udn.com"),("自由時報","ltn.com.tw"),("鉅亨網","cnyes.com"),("中央社","cna.com.tw"),("ETtoday","ettoday.net"),("NOWnews","nownews.com"),("中時","chinatimes.com"),("Yahoo","yahoo.com"),("工商時報","ctee.com.tw")]
def nm(h): return next((a for a,b in N if h==b or h.endswith("."+b)),h)
from multiprocessing import Pool
def find(t): return tuple({D[x.group(0)] for x in nr.finditer(t)})
if __name__=="__main__":
    c=duckdb.connect()
    c.sql("copy (select url_hostname,title,publish_date,warc_date,url from read_parquet('work/m/*.parquet') where publish_date between '2024-01-01' and '2025-12-31' qualify row_number() over(partition by url order by warc_date)=1 order by publish_date) to 'work/all.parquet' (format parquet,compression zstd)")
    rows=c.sql("select url_hostname,publish_date,title,url,strftime(warc_date at time zone 'Asia/Taipei','%Y-%m-%d %H:%M') from 'work/all.parquet'").fetchall()
    al=collections.Counter();ss=collections.Counter();mo=collections.defaultdict(collections.Counter);ev=collections.defaultdict(set);out=[]
    TT=[re.split(r"\s[|\-–]\s",r[2])[0].strip() for r in rows]
    ix=[i for i,t in enumerate(TT) if FIN.search(t) and "速報" not in t]
    with Pool(4) as p: FF=dict(zip(ix,p.map(find,[TT[i] for i in ix],chunksize=2000)))
    print("cand",len(ix),flush=True)
    for i,(h,d,t,u,w) in enumerate(rows):
        s=nm(h);al[s]+=1
        if i not in FF: continue
        if h.startswith(("sports.","star.","ent.","game.","fashion.","travel.","pets.")): continue
        t0=TT[i];f=set(FF[i])
        if len(f)==1 :
            k=next(iter(f));out.append((d,k,s,t0,u,w));ss[s]+=1;mo[d[:7]][s]+=1;ev[(k,d)].add(s)
    with open("work/tw_single_stock_titles_2024_2025.csv","w",newline="",encoding="utf-8-sig") as g:
        w=csv.writer(g);w.writerow(["發布日期","股號","媒體","標題","網址","收錄時間_台北"]);w.writerows(out)
    print("total",len(rows),al.most_common(12));print("single",len(out),ss.most_common())
    print("stock-days",len(ev),">=2",sum(len(v)>1 for v in ev.values()),">=3",sum(len(v)>2 for v in ev.values()))
    for m in sorted(mo): print(m,dict(mo[m]))
    print(os.path.getsize("work/all.parquet")/1e6,os.path.getsize("work/tw_single_stock_titles_2024_2025.csv")/1e6)
    # 重跑資料 zip 只需要這些網站含財經用語的標題，條件和 01b 相同
    import pandas as pd
    src=open("../01b_build_dataset_multi.py",encoding="utf-8").read()
    H=re.findall(r'"([\w.]+\.(?:com|tw|net))":',src);F=re.search(r'^FIN = re\.compile\("(.*)"\)',src,re.M).group(1)
    d=pd.read_parquet("work/all.parquet");d=d[d.url_hostname.isin(H)&d.title.str.contains(F)]
    d.to_parquet("work/titles_2024_2025.parquet",compression="zstd",index=False);print("titles_2024_2025",len(d))
