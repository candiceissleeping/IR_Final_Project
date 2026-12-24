# 其他媒體的資料是怎麼來的

這裡的程式把公開來源整理成重跑資料 zip 裡的檔案。**一般重跑不需要執行，直接用 zip 即可**（見 [docs/rerun.md](../docs/rerun.md)）。

程式是 2026-12-24 蒐集資料時實際使用的版本，只改了檔案路徑、固定資料版本，並調整成可在 Windows 執行。鉅亨網的資料另外用 `00_collect_browser.js` 蒐集。

## 來源

| 資料 | 來源 | 版本 |
|---|---|---|
| 新聞標題 | Hugging Face `ruggsea/infini-news-corpus` | `7f8fe13b0833c005365b81f1dee7c20b7087769b`（下載時沒有記錄，由檔案雜湊值推定） |
| 上市股價 | Hugging Face `kknono668/stock-db` 的 `stock.db` | `44fc575e0e9a17ab7911cc9362299c3b9d9f0cd1` |
| 上櫃股價、股票清單 | FinMind API | 沒有版本編號，之後重抓可能不同 |

## 步驟

在 `data_prep/` 執行，輸出都在 `data_prep/work/`（不進版本控制）。需要另外安裝 `duckdb`。

```bash
# 1. 下載標題：24 個月，共傳輸約 330 GB，只留下台灣新聞網站的標題
for y in 2024 2025; do for m in $(seq 12); do python fetch_titles.py $y $m; done; done

# 2. 粗篩出只提到一檔個股、含財經用語的標題
python filter_titles.py

# 3. 公司名稱在財經標題中出現的比例，用來排除「統一」「世界」等日常用語
python alias_ratio.py

# 4. 股價
curl -L -o work/stock.db https://huggingface.co/datasets/kknono668/stock-db/resolve/44fc575e0e9a17ab7911cc9362299c3b9d9f0cd1/stock.db
python fetch_otc_finmind.py otc_codes.json work/otc.csv
python build_prices.py work/stock.db work/otc.csv work/prices.csv && gzip work/prices.csv
python fetch_otc_finmind.py otc_extra_codes.json work/otc_extra.csv
curl -o work/finmind_stock_info.json "https://api.finmindtrade.com/api/v4/data?dataset=TaiwanStockInfo"
```

第 1 步每月會印出 `failed`，不是 0 就要重跑該月。想先試試看，可以只抓前幾個檔案：`python fetch_titles.py 2024 1 3`。

完成後，把 `work/` 裡的 `tw_single_stock_titles_2024_2025.csv`、`prices.csv.gz`、`otc_extra.csv`、`finmind_stock_info.json`、`ratio.json` 放進 `data/`，`titles_2024_2025.parquet` 放進 `data/news_titles/`。

## 能不能重現

| 步驟 | 檢查方式 | 結果 |
|---|---|---|
| 1 下載 | 沒有重抓全部，從 6 個月抽 8 個原始檔重抓 | 篩出的標題都在我們的資料中，內容相同 |
| 2 粗篩 | 用同一批標題重跑 | 58,129 則完全相同 |
| 3 比例 | 用同一批標題重跑 | **不會完全相同**：隨機抽樣會受資料順序影響，改用重算的比例，最後保留的標題約有 1% 不同 |
| 4 股價 | 沒有重新下載檢查 | — |

所以要得到和報告相同的數字，請用 zip。
