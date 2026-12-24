# 重跑資料是怎麼來的

這裡的程式從公開來源重做重跑資料 zip 裡的 8 個檔案。**一般重跑不需要執行，直接用 zip 即可**（見 [docs/rerun.md](../docs/rerun.md)）。

篩選規則和 2026-12-24、25 蒐集資料時相同；下載方式改成只抓需要的欄位，並整理成一個指令。

## 來源

| 資料 | 來源 | 版本 |
|---|---|---|
| 其他媒體的標題 | Hugging Face `ruggsea/infini-news-corpus` | `7f8fe13b0833c005365b81f1dee7c20b7087769b`（下載時沒有記錄，由檔案雜湊值推定） |
| 上市股價 | Hugging Face `kknono668/stock-db` 的 `stock.db` | `44fc575e0e9a17ab7911cc9362299c3b9d9f0cd1` |
| 上櫃股價、股票清單 | FinMind API | 沒有版本編號 |
| 鉅亨網標題、股價 | 鉅亨網網站，由 `00_collect_browser.js` 蒐集 | 網站目前的內容 |
| 鉅亨網的類股 | 證交所國際證券辨識號碼一覽表 | 網站目前的內容 |

## 執行

需要 Chrome、約 5 GB 磁碟空間，另外安裝 `duckdb` 和 `websocket-client`。執行前請自行確認各網站的使用條款。

```bash
python data_prep/run_all.py
```

- 輸出在 `data_prep/work/data/`；用環境變數 `HK_WORK` 可改放別的資料夾。
- 約 40–80 分鐘，傳輸約 24 GB。標題的原始檔共 330 GB，這裡只抓需要的 5 個欄位。
- 可中斷續跑，已完成的步驟會跳過。FinMind 未登入時有流量限制，程式會自動等待。

和 zip 的資料比較：

```bash
python data_prep/compare_data.py data_prep/work/data data
```

| 程式 | 用途 |
|---|---|
| `run_all.py` | 執行下面所有步驟 |
| `fetch_titles.py`、`filter_titles.py` | 下載標題；粗篩出只提到一檔個股、含財經用語的標題 |
| `alias_ratio.py` | 公司名稱在財經標題中出現的比例，用來排除「統一」「世界」等日常用語 |
| `fetch_otc_finmind.py`、`build_prices.py` | 抓上櫃股價；合併上市和上櫃股價 |
| `collect_cnyes.py` | 在獨立的 Chrome 執行 `00_collect_browser.js` |
| `compare_data.py` | 比較兩份資料 |

## 重做結果

2026-12-25 實際從頭重做一次，和 zip 比較：

| 檔案 | 結果 |
|---|---|
| 其他媒體的標題（2 個檔案） | 內容完全相同 |
| `hk_news.tsv`、`hk_prices.csv` | 內容完全相同 |
| `prices.csv.gz`、`finmind_stock_info.json` | 內容完全相同 |
| `otc_extra.csv` | 共同的 307 檔完全相同，重做的多 42 檔（zip 當時沒有抓完整） |
| `ratio.json` | 不同，因為是隨機抽樣計算 |

用重做的資料重跑分析，結論不變：

| 指標 | zip | 重做 |
|---|---:|---:|
| 可用標題 | 45,101 | 45,383 |
| MAE：LM-Dirichlet（bigram） | 2.376（比基準低 12.1%） | 2.370（低 12.1%） |
| MAE：混合法 | 2.236（低 17.3%） | 2.229（低 17.3%） |
| 選出的用語（漲／跌） | 114／33 | 113／33（共同 145 個） |
| 用語強度兩年等級相關 | 0.94 | 0.93 |
| 殺人指數平均 [95% 信賴區間] | 0.94 [0.82, 1.07] | 1.00 [0.87, 1.13] |

差異來自 `ratio.json`（其他媒體的標題多 327 則、少 155 則）和多出的股價（143 則補上漲跌幅）。最好的檢索模型由 BM25+W2V 變成 Word2Vec（都用 jieba），兩者本來就很接近。

這是同一天重做的結果；鉅亨網和 FinMind 的內容之後可能會變。**要得到和報告相同的數字，請用 zip。**
