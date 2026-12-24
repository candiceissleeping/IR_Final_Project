"""以 FinMind 抓上櫃股票 2024–2025 每日開高低收；可中斷續抓。用法：python fetch_otc_finmind.py codes.json out.csv [秒數上限]"""
import sys,json,csv,os,time,urllib.error,urllib.request,urllib.parse
from concurrent.futures import ThreadPoolExecutor
codes=json.load(open(sys.argv[1]));out=sys.argv[2];lim=float(sys.argv[3]) if len(sys.argv)>3 else 1e9
done=set()
if os.path.exists(out): done={r[0] for r in csv.reader(open(out))}
t0=time.time();pause=[0.0]   # 遇到流量限制時，所有執行緒照對方指定的時間一起等
def get(c):
    q=dict(dataset="TaiwanStockPrice",data_id=c,start_date="2023-12-15",end_date="2025-12-31")
    if os.environ.get("FINMIND_TOKEN"): q["token"]=os.environ["FINMIND_TOKEN"]
    while time.time()-t0<lim:
        time.sleep(max(0,min(pause[0]-time.time(),lim)))
        try: return c,json.load(urllib.request.urlopen("https://api.finmindtrade.com/api/v4/data?"+urllib.parse.urlencode(q),timeout=30))["data"]
        except urllib.error.HTTPError as e:
            try: w=float(json.loads(e.read()).get("retry_after") or 0)
            except Exception: w=0
            w=w or {402:60,403:600,429:60}.get(e.code,6)
            if pause[0]<time.time()+w-5: pause[0]=time.time()+w+5;print("HTTP",e.code,"等待",round(w),"秒",flush=True)
        except Exception: time.sleep(6)
    return c,None
todo=[c for c in codes if c not in done];n=0
with open(out,"a",newline="") as f,ThreadPoolExecutor(3) as p:
    w=csv.writer(f)
    for c,d in p.map(get,todo):
        if d is None: continue
        n+=1
        for x in d: w.writerow([c,x["date"],x["open"],x["max"],x["min"],x["close"],x["spread"],"FinMind"])
        f.flush()
print("新抓",n,"檔；尚缺",len(todo)-n)
