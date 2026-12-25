# 取得資料與重跑

## 1. 取得資料

原始資料不放進 repo，另外打包成 `標題殺人指數_重跑資料_2026-12-25.zip`（約 27 MB），請勿公開轉傳。

1. 取得資料 zip，照 README〈怎麼重跑〉核對 SHA-256，一致才使用。
2. 解壓縮到 repo 的根目錄（和 `README.md` 同一層），會產生 `data/` 資料夾。
3. 確認有 `data/hk_news.tsv`，不要變成 `data/data/`。

不需要改程式或設定資料路徑，`data/` 也不會被 commit。

| 檔案 | 內容 |
|---|---|
| `hk_news.tsv`、`hk_prices.csv` | 鉅亨網新聞標題與股價，2026-12-25 用 `00_collect_browser.js` 重抓 |
| `tw_single_stock_titles_2024_2025.csv` | 多家媒體粗篩後的單一個股標題 |
| `news_titles/titles_2024_2025.parquet` | 8 家媒體和 Yahoo 的網站中，含財經用語的標題 |
| `prices.csv.gz`、`otc_extra.csv` | 上市櫃股價 |
| `finmind_stock_info.json`、`ratio.json` | 股票清單與類股；公司名稱是否為日常用語的比例 |

沒有 zip 時，可以用 `00_collect_browser.js` 蒐集鉅亨網的部分（在 news.cnyes.com 的瀏覽器 Console 執行），把產生的 `hk_news.tsv`、`hk_prices.csv` 放進 `data/`。蒐集前請自行確認網站的使用條款，重新蒐集的結果可能略有出入。

## 2. 安裝套件

```bash
pip install jieba rank_bm25 gensim scikit-learn pandas numpy scipy matplotlib pyarrow
```

圖表需要 Noto Sans CJK 或微軟正黑體，否則中文會顯示成方框。

第一次執行 `02` 時，會從 jieba 官方 repo 下載繁體詞典 `dict.txt.big`（約 8 MB）到 `data/`，並核對 SHA-256。連不上網路時，請自行下載後放到 `data/dict.txt.big`，或用環境變數 `HK_JIEBA_DICT` 指定路徑。

## 3. 重跑最新版本

在 repo 根目錄用 Git Bash 執行：

```bash
# 建立資料集：修正後的鉅亨網、其他 7 家媒體、兩者合併（最新版本）
HK_OUT=out_checks/cnyes_fixed python 01_build_dataset.py
HK_OUT=out_checks/other_media python 01b_build_dataset_multi.py --exclude 鉅亨網
HK_OUT=out_latest             python 01c_merge_media.py out_checks/cnyes_fixed out_checks/other_media

# 分析：cnyes_fixed 約 10 分鐘，out_latest 約 75 分鐘（兩核心的電腦）
for d in out_checks/cnyes_fixed out_latest; do
  HK_OUT=$d python 02_retrieval.py same
  HK_OUT=$d python 03_lexicon_index.py
  HK_OUT=$d python 04_figures.py
done
python 05_compare_media.py
```

## 4. 只重跑鉅亨網（初始版本的流程）

`HK_OUT` 是輸出資料夾。**沒有設定就會覆寫初始版本的 `out/`。**

```bash
export HK_OUT=out_test
python 01_build_dataset.py          # 約 10 秒
python 02_retrieval.py same         # 約 10 分鐘
python 03_lexicon_index.py          # 約 10 秒（需先跑完 02）
python 04_figures.py
python 02_retrieval.py react        # 對照用，約 10 分鐘
```

`out/` 是方法修正前的結果，用的是 2026-11-29 蒐集的資料。這份原始資料不在 zip 裡；用修正後的程式重跑它的結果在 `out_checks/initial_fixed/`。

## 其他

- `dataset.csv`、`all_titles.csv`、`ki_headlines_2025.csv`、`retrieval_examples_*.csv` 含逐則標題，重跑後會在本機產生，但不進版本控制。
- 隨機種子固定為 20；Word2Vec 以單執行緒訓練，結果可重現。
- `out_checks/` 的重跑方式見 [out_checks/README.md](../out_checks/README.md)。
