"""下載 Infini-News 的標題，只留下台灣新聞網站 → m/YYYY_MM.parquet
用法：python fetch_titles.py            全部 24 個月（已完成的月份會跳過）
      python fetch_titles.py 2024 1     只抓一個月

原始檔共 330 GB，這裡用 HTTP Range 只抓需要的 5 個欄位，約為 6%。篩選條件和原本蒐集時相同。
"""
import io,json,re,sys,threading,time,urllib.error,urllib.request
from concurrent.futures import ThreadPoolExecutor
import pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq
from paths import WORK
DS="ruggsea/infini-news-corpus";REV="7f8fe13b0833c005365b81f1dee7c20b7087769b"
API=f"https://huggingface.co/api/datasets/{DS}/tree/{REV}/data/";B=f"https://huggingface.co/datasets/{DS}/resolve/{REV}/"
H=r"(^|\.)(cnyes\.com|udn\.com|ltn\.com\.tw|cna\.com\.tw|ettoday\.net|nownews\.com|chinatimes\.com|ctee\.com\.tw|moneydj\.com|setn\.com|tvbs\.com\.tw|storm\.mg|technews\.tw|businesstoday\.com\.tw|wealth\.com\.tw|cmoney\.tw|mirrormedia\.mg|ebc\.net\.tw|newtalk\.tw|ctwant\.com|ftnn\.com\.tw|bnext\.com\.tw|businessweekly\.com\.tw|digitimes\.com|tw\.news\.yahoo\.com|tw\.stock\.yahoo\.com)$"
C=["url_hostname","title","publish_date","warc_date","url"]
THREADS=24;TAIL=1<<17;GAP=1<<18
st={"bytes":0,"err":{}};lk=threading.Lock();pause=[0.0]

def get(u,a=None,b=None,n=10):
    """回傳 (內容, 轉址後的網址)；遇到 429 時全部執行緒一起等。"""
    for i in range(n):
        time.sleep(max(0,pause[0]-time.time()))
        try:
            r=urllib.request.Request(u,headers={} if a is None else {"Range":f"bytes={a}-{b-1}"})
            with urllib.request.urlopen(r,timeout=60) as f: d=f.read();v=f.url
            if a is not None and len(d)!=b-a: raise OSError("長度不符")
            with lk: st["bytes"]+=len(d)
            return d,v
        except urllib.error.HTTPError as e:
            k=e.code;w=int(e.headers.get("Retry-After") or 0) or 5*(i+1)
            if k==429: pause[0]=max(pause[0],time.time()+w)
            else: time.sleep(w)
        except Exception as e: k=type(e).__name__;time.sleep(2*(i+1))
        with lk: st["err"][str(k)]=st["err"].get(str(k),0)+1
    raise RuntimeError("下載失敗 "+u[:120])

class Sparse(io.RawIOBase):
    """只含已下載區段的檔案"""
    def __init__(s,n): s.n,s.p,s.seg=n,0,[]
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.p
    def seek(s,o,w=0): s.p={0:o,1:s.p+o,2:s.n+o}[w];return s.p
    def read(s,k=-1):
        k=s.n-s.p if k<0 else min(k,s.n-s.p)
        for a,d in s.seg:
            if a<=s.p and s.p+k<=a+len(d): r=d[s.p-a:s.p-a+k];s.p+=k;return r
        raise OSError(f"未下載的區段 {s.p}+{k}")

def one(x):
    n=x["size"];a=max(0,n-TAIL);d,v=get(B+x["path"],a,n)          # v 是轉址後的檔案網址，後面不必再查詢
    m=int.from_bytes(d[-8:-4],"little")+8
    if m>len(d): a=n-m;d,_=get(B+x["path"],a,n)
    s=Sparse(n);s.seg.append((a,d));md=pq.ParquetFile(s).metadata;R=[]
    for g in range(md.num_row_groups):
        for i in range(md.num_columns):
            c=md.row_group(g).column(i)
            if c.path_in_schema in C:
                o=min(y for y in (c.dictionary_page_offset,c.data_page_offset) if y);R.append([o,o+c.total_compressed_size])
    R.sort();J=[R[0]]
    for r in R[1:]:
        if r[0]-J[-1][1]<=GAP: J[-1][1]=max(J[-1][1],r[1])
        else: J.append(r)
    for a,b in J:
        try: e,_=get(v,a,b,2)
        except RuntimeError: e,_=get(B+x["path"],a,b)             # 檔案網址過期時重新查詢
        s.seg.append((a,e))
    s.p=0;t=pq.ParquetFile(s).read(columns=C)
    return t.filter(pc.match_substring_regex(pc.fill_null(t["url_hostname"],""),H)),t.num_rows

def month(y,m):
    o=WORK/"m"/f"{y}_{m:02d}.parquet"
    if o.exists(): print(o.name,"已存在，跳過",flush=True);return
    t0=time.time();b0=st["bytes"]
    fs=[x for x in json.loads(get(f"{API}year={y}/month={m:02d}?limit=1000")[0]) if x["path"].endswith(".parquet")]
    with ThreadPoolExecutor(THREADS) as p: r=list(p.map(one,fs))
    T=pa.concat_tables([a for a,_ in r]);tmp=o.with_suffix(".tmp");pq.write_table(T,tmp,compression="zstd");tmp.replace(o)
    print(json.dumps(dict(ym=[y,m],files=len(fs),rows=sum(b for _,b in r),kept=T.num_rows,sec=round(time.time()-t0),GB=round((st["bytes"]-b0)/1e9,2),err=st["err"])),flush=True)

if __name__=="__main__":
    (WORK/"m").mkdir(parents=True,exist_ok=True);a=[int(x) for x in sys.argv[1:]]
    for y,m in [tuple(a[:2])] if a else [(y,m) for y in (2024,2025) for m in range(1,13)]: month(y,m)
