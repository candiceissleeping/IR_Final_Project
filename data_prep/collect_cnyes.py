"""在獨立的 Chrome 裡，原封不動執行 00_collect_browser.js → data/hk_news.tsv、data/hk_prices.csv
類股取自證交所的國際證券辨識號碼一覽表。需要 Chrome 和 websocket-client。執行前請自行確認網站的使用條款。
"""
import json,os,re,shutil,subprocess,time,urllib.request
from pathlib import Path
import websocket
from paths import ROOT,WORK
OUT=WORK/"data";OUT.mkdir(parents=True,exist_ok=True);PORT=9333

def industry():
    o={}
    for m in (2,4):                                               # 2 上市、4 上櫃
        r=urllib.request.Request(f"https://isin.twse.com.tw/isin/C_public.jsp?strMode={m}",headers={"User-Agent":"Mozilla/5.0"})
        h=urllib.request.urlopen(r,timeout=90).read().decode("ms950","replace")
        for tr in re.findall(r"<tr>(.*?)</tr>",h,re.S|re.I):
            td=[re.sub(r"<.*?>","",c).strip() for c in re.findall(r"<td.*?>(.*?)</td>",tr,re.S|re.I)]
            if len(td)>=5 and re.match(r"[1-9]\d{3}\s",td[0].replace("\u3000"," ")): o[td[0][:4]]=td[4]
    assert len(o)>1500,len(o);return o

ind=industry();print("類股",len(ind),flush=True)
src=(ROOT/"00_collect_browser.js").read_text(encoding="utf-8")
parts=["// "+p for p in re.split(r"(?m)^// -{20,} (?=\(\d\))",src)[1:]];assert len(parts)==3
exe=next(p for p in (os.environ.get("CHROME"),shutil.which("chrome"),shutil.which("google-chrome"),r"C:\Program Files\Google\Chrome\Application\chrome.exe","/Applications/Google Chrome.app/Contents/MacOS/Google Chrome") if p and Path(p).exists())
ch=subprocess.Popen([exe,"--headless=new",f"--remote-debugging-port={PORT}",f"--user-data-dir={WORK/'chrome-profile'}","--no-first-run","--disable-background-timer-throttling","about:blank"])
try:
    for _ in range(40):
        try: tabs=json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/json"));break
        except Exception: time.sleep(.5)
    ws=websocket.create_connection([t for t in tabs if t["type"]=="page"][0]["webSocketDebuggerUrl"],suppress_origin=True,timeout=60);n=0
    def cmd(m,**p):
        global n;n+=1;i=n;ws.send(json.dumps({"id":i,"method":m,"params":p}))
        while True:
            r=json.loads(ws.recv())
            if r.get("id")==i:
                if "error" in r or "exceptionDetails" in r.get("result",{}): raise RuntimeError(str(r)[:500])
                return r["result"]
    ev=lambda e:cmd("Runtime.evaluate",expression=e,returnByValue=True)["result"].get("value")
    cmd("Browser.setDownloadBehavior",behavior="allow",downloadPath=str(OUT))
    cmd("Page.navigate",url="https://news.cnyes.com/news/cat/tw_stock");time.sleep(8)
    # 記下原程式自己印出的 news done / price done
    ev("window.__log=[];const _l=console.log;console.log=(...a)=>{window.__log.push(a.map(x=>typeof x==='object'?JSON.stringify(x):String(x)).join(' '));_l(...a)};0")
    def wait(word,limit=1500):
        t=time.time()
        while time.time()-t<limit:
            time.sleep(5);hit=ev(f"window.__log.find(x=>x.startsWith('{word}'))")
            if hit: print(hit,f"({time.time()-t:.0f}s)",flush=True);return
        raise TimeoutError(word)
    for f in ("hk_news.tsv","hk_prices.csv"): (OUT/f).unlink(missing_ok=True)
    ev(parts[0]);wait("news done");ev(parts[1]);wait("price done")
    ev(parts[2]);ev(f"exportFiles({json.dumps(ind,ensure_ascii=False)})")
    for _ in range(60):
        time.sleep(1)
        if all((OUT/f).exists() for f in ("hk_news.tsv","hk_prices.csv")) and not list(OUT.glob("*.crdownload")): break
    else: raise TimeoutError("匯出")
finally:
    try: cmd("Browser.close")
    except Exception: ch.terminate()
