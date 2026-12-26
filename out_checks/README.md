# 檢查用的結果

一般不用看這裡。最新結果在 `out_latest/`，初始版本在 `out/`。各組的結論見 [docs/latest_version.md](../docs/latest_version.md)〈補充檢查〉。

| 資料夾 | 新聞來源 | 和最新版本的差別 |
|---|---|---|
| `cnyes_fixed/` | 重抓的鉅亨網 | 沒有其他媒體。**已用方法修正後的程式重跑** |
| `initial_fixed/` | 2026-11-29 蒐集的鉅亨網（和 `out/` 同一份） | 沒有其他媒體。**方法修正後的程式**，用來和 `out/` 比較修正前後 |
| `cnyes_rerun/` | 重抓的鉅亨網 | 沒有其他媒體，且使用修正前的 `01` |
| `public_cnyes/` | 公開資料集裡的鉅亨網 | 沒有其他媒體，鉅亨網只有約三分之一的標題 |
| `public_media/` | 公開資料集裡的 8 家媒體 | 鉅亨網只有約三分之一的標題 |
| `public_media_adj/` | 同上 | 另把描述前一交易日的標題改對前一交易日 |

`cnyes_rerun/` 和三個 `public_*/` 是 2026-12-25 方法修正前的程式算的，沒有重跑；修正的內容見 [docs/method_fix.md](../docs/method_fix.md)。`initial_fixed/` 用的原始資料不在資料 zip 裡。

重跑時還會產生 `other_media/`，是合併前的中間檔，不進版本控制。

## 重跑

先照 [docs/rerun.md](../docs/rerun.md) 取得資料，再於 repo 根目錄用 Git Bash 執行：

```bash
git show 25021d8:01_build_dataset.py > 01_old.py   # 修正前的 01，用完可刪除
HK_OUT=out_checks/cnyes_rerun      python 01_old.py
HK_OUT=out_checks/cnyes_fixed      python 01_build_dataset.py
HK_OUT=out_checks/public_cnyes     python 01b_build_dataset_multi.py --media 鉅亨網
HK_OUT=out_checks/public_media     python 01b_build_dataset_multi.py
HK_OUT=out_checks/public_media_adj python 01b_build_dataset_multi.py --align adj
for d in cnyes_rerun cnyes_fixed public_cnyes public_media public_media_adj; do
  HK_OUT=out_checks/$d python 02_retrieval.py same
  HK_OUT=out_checks/$d python 03_lexicon_index.py
  HK_OUT=out_checks/$d python 04_figures.py
done
```
