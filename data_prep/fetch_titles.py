"""下載 Infini-News 一個月的新聞，只留下台灣新聞網站的標題 → work/m/YYYY_MM.parquet
用法（在 data_prep/ 執行）：python fetch_titles.py 2024 1 [只抓前幾個檔案，測試用]"""
import sys,json,urllib.request,urllib.error,os,time,threading
from concurrent.futures import ThreadPoolExecutor as P
import pyarrow.parquet as pq, pyarrow.compute as pc, pyarrow as pa
y,m=int(sys.argv[1]),int(sys.argv[2]);W=8;N=int(sys.argv[3]) if len(sys.argv)>3 else None
REV="7f8fe13b0833c005365b81f1dee7c20b7087769b";os.makedirs("work/m",exist_ok=True)
B="https://huggingface.co/datasets/ruggsea/infini-news-corpus/resolve/"+REV+"/"
H=r"(^|\.)(cnyes\.com|udn\.com|ltn\.com\.tw|cna\.com\.tw|ettoday\.net|nownews\.com|chinatimes\.com|ctee\.com\.tw|moneydj\.com|setn\.com|tvbs\.com\.tw|storm\.mg|technews\.tw|businesstoday\.com\.tw|wealth\.com\.tw|cmoney\.tw|mirrormedia\.mg|ebc\.net\.tw|newtalk\.tw|ctwant\.com|ftnn\.com\.tw|bnext\.com\.tw|businessweekly\.com\.tw|digitimes\.com|tw\.news\.yahoo\.com|tw\.stock\.yahoo\.com)$"
C=["url_hostname","title","publish_date","warc_date","url"]
def get(u,n=8):
    for i in range(n):
        try: return urllib.request.urlopen(u,timeout=60).read()
        except urllib.error.HTTPError as e:
            st["err"][e.code]=st["err"].get(e.code,0)+1
            time.sleep(int(e.headers.get("Retry-After") or 0) or 5*(i+1))
        except Exception as e:
            k=type(e).__name__;st["err"][k]=st["err"].get(k,0)+1;time.sleep(2*(i+1))
    raise RuntimeError(u)
st={"err":{},"bytes":0,"rows":0,"done":0};lk=threading.Lock()
fs=[x["path"] for x in json.loads(get(f"https://huggingface.co/api/datasets/ruggsea/infini-news-corpus/tree/{REV}/data/year={y}/month={m:02d}?limit=1000"))][:N]
t0=time.time()
def one(p):
    try: b=get(B+p)
    except Exception as e: return p
    f=pq.ParquetFile(pa.BufferReader(b));t=f.read(columns=C)
    k=t.filter(pc.match_substring_regex(pc.fill_null(t["url_hostname"],""),H))
    with lk: st["bytes"]+=len(b);st["rows"]+=t.num_rows;st["done"]+=1
    return k
r=list(P(W).map(one,fs));bad=[x for x in r if isinstance(x,str)]
T=pa.concat_tables([x for x in r if not isinstance(x,str)])
pq.write_table(T,f"work/m/{y}_{m:02d}.parquet",compression="zstd")
print(json.dumps(dict(ym=[y,m],files=len(fs),failed=len(bad),sec=round(time.time()-t0),GB=st["bytes"]/1e9,rows=st["rows"],kept=T.num_rows,outMB=os.path.getsize(f"work/m/{y}_{m:02d}.parquet")/1e6,err=st["err"])))
