"""從公開來源重做重跑資料 zip 裡的 8 個檔案 → HK_WORK/data/
用法：HK_WORK=/d/hk_work python data_prep/run_all.py
可中斷續跑：已完成的步驟會跳過。各步驟的紀錄在 HK_WORK/logs/。
"""
import gzip,os,shutil,subprocess,sys,time,urllib.request
from concurrent.futures import ThreadPoolExecutor
from paths import WORK
HERE=os.path.dirname(os.path.abspath(__file__));DATA=WORK/"data";LOG=WORK/"logs"
for p in (DATA/"news_titles",LOG): p.mkdir(parents=True,exist_ok=True)
STOCK_DB="https://huggingface.co/datasets/kknono668/stock-db/resolve/44fc575e0e9a17ab7911cc9362299c3b9d9f0cd1/stock.db"
INFO="https://api.finmindtrade.com/api/v4/data?dataset=TaiwanStockInfo"

def step(name,fn):
    ok=LOG/f"{name}.ok"
    if ok.exists(): print(name,"已完成，跳過",flush=True);return
    t=time.time();print(name,"開始",flush=True);fn();ok.write_text("ok");print(name,f"完成（{time.time()-t:.0f} 秒）",flush=True)
def py(log,*a):
    with open(LOG/f"{log}.log","a",encoding="utf-8") as f:
        subprocess.run([sys.executable,"-X","utf8","-u",*a],cwd=HERE,env={**os.environ,"HK_WORK":str(WORK)},stdout=f,stderr=f,check=True)
def dl(u,dst):
    tmp=str(dst)+".part"
    with urllib.request.urlopen(u,timeout=120) as r,open(tmp,"wb") as f: shutil.copyfileobj(r,f,1<<20)
    os.replace(tmp,dst)
def otc():                                                        # 同一個 API 有流量限制，兩份清單依序抓
    py("otc","fetch_otc_finmind.py","otc_codes.json",str(WORK/"otc.csv"))
    py("otc","fetch_otc_finmind.py","otc_extra_codes.json",str(WORK/"otc_extra.csv"))
def titles(): step("titles",lambda:py("titles","fetch_titles.py"));step("filter",lambda:py("filter","filter_titles.py"));step("ratio",lambda:py("ratio","alias_ratio.py"))
def prices():
    with ThreadPoolExecutor(2) as p:
        for f in [p.submit(step,"stock_db",lambda:dl(STOCK_DB,WORK/"stock.db")),p.submit(step,"otc",otc)]: f.result()
    def build():
        py("prices","build_prices.py",str(WORK/"stock.db"),str(WORK/"otc.csv"),str(WORK/"prices.csv"))
        with open(WORK/"prices.csv","rb") as a,gzip.open(DATA/"prices.csv.gz","wb") as b: shutil.copyfileobj(a,b)
        shutil.copy(WORK/"otc_extra.csv",DATA)
    step("prices",build)

if __name__=="__main__":
    jobs=[titles,prices,lambda:step("stock_info",lambda:dl(INFO,DATA/"finmind_stock_info.json")),lambda:step("cnyes",lambda:py("cnyes","collect_cnyes.py"))]
    bad=0
    with ThreadPoolExecutor(4) as p:
        for f in [p.submit(j) for j in jobs]:
            try: f.result()
            except Exception as e: bad=1;print("失敗：",e,flush=True)
    if bad: sys.exit("有步驟失敗，修正後重新執行即可，已完成的步驟會跳過")
    for a in ("tw_single_stock_titles_2024_2025.csv","ratio.json"): shutil.copy(WORK/a,DATA)
    shutil.copy(WORK/"titles_2024_2025.parquet",DATA/"news_titles")
    print("全部完成：",DATA)
