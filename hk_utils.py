"""共用工具：路徑、斷詞、遮蔽、評估指標。

標題殺人指數 — IR 期末專題（第二十組）
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("HK_DATA", ROOT / "data"))
OUT = Path(os.environ.get("HK_OUT", ROOT / "out"))
OUT.mkdir(parents=True, exist_ok=True)

SEED = 20
MAX_ABS_RET = 0.105          # 超過漲跌幅限制者視為異常（與 01 相同）

# ---------------------------------------------------------------- 載入資料集
# 欄目標籤：〈焦點股〉、開頭的【鑫攻略早報】、《熱門族群》、「熱門股》」等
COLUMN_RE = re.compile(r"〈[^〉]*〉|^\s*【[^】]*】|^\s*《[^》]*》|^\s*[^\s《》]{1,8}》")


def strip_column(s: str) -> str:
    """移除欄目標籤。欄目是中繼資料，不是記者下標的用語；留著會讓檢索靠欄目配對。"""
    return re.sub(r"\s+", " ", COLUMN_RE.sub(" ", s)).strip()


def load_dataset(align: str = "same"):
    """讀取 01 的輸出，套用排除規則、移除欄目標籤，並加上對齊後的漲跌幅 `ret`。

    same（描述對齊）：標題對應它所描述的交易日。
        盤中、盤後發布 → 發布當日；盤前（09:00 前）發布 → 前一交易日
        （盤前標題描述的是前一日行情：含漲向用語者，前一日漲跌幅中位數 9.9%，當日只有 0.2%）
    react（反應對齊，提案原規則）：收盤前 → 當日；收盤後或非交易日 → 下一交易日
    """
    import pandas as pd

    df = pd.read_csv(OUT / "dataset.csv", dtype={"code": str}, low_memory=False)
    df = df[(df["is_template"] == 0) & (df["is_ipo"] == 0) & (df["is_market"] == 0) & df["masked"].notna()].copy()
    df["masked"] = df["masked"].map(strip_column)
    if align == "same":
        pre = df["session"].astype(str) == "盤前"
        df["ret"] = np.where(pre, df["ret_prev"], df["ret_same"])
    else:
        df["ret"] = df[f"ret_{align}"]
    df.loc[df["ret"].abs() > MAX_ABS_RET, "ret"] = np.nan
    return df.reset_index(drop=True)


def load_all_titles():
    """全部標題（含提及多檔個股者）的遮蔽文字，只供無監督步驟使用（PAT-tree 詞組、Word2Vec）。"""
    import pandas as pd

    t = pd.read_csv(OUT / "all_titles.csv")
    t = t[t["masked"].notna()].copy()
    t["masked"] = t["masked"].map(strip_column)
    return t

# ---------------------------------------------------------------- 遮蔽與斷詞
_NUM = re.compile(r"[0-9０-９]+(?:[.,．][0-9０-９]+)*\s*(?:%|％|趴|元|億|萬|兆|倍|檔|點|成|年|月|日|季|Q[1-4])?")
_CODE = re.compile(r"[(（]\s*\d{4,6}\s*[-－]?\s*(?:TW|TWO)?\s*[)）]")
_PUNCT = re.compile(r"[\s　,，。.、:：;；!！?？\"“”‘’'()（）\[\]【】〈〉《》<>「」『』/／\\|｜~～…·•＋+=＝*＊&＆#＃@＠^$％%-]+")


def mask_title(title: str, name_re: re.Pattern | None) -> str:
    """遮蔽公司名稱、股票代號與數字，避免僅因同一公司或相同數字而相似。"""
    s = _CODE.sub(" ", title)
    if name_re is not None:
        s = name_re.sub(" ", s)
    s = _NUM.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def char_ngrams(s: str, n: int = 2) -> list[str]:
    """字元 n-gram（以標點切段後在段內取 n-gram）。"""
    out: list[str] = []
    for seg in _PUNCT.split(s):
        if not seg:
            continue
        if len(seg) < n:
            out.append(seg)
        else:
            out.extend(seg[i:i + n] for i in range(len(seg) - n + 1))
    return out


# jieba 預設詞典以簡體語料為主，會把「漲停」切成「攻漲／停鎖」「燈漲／停」
# （本專案標題中 384 則含「漲停」，有 308 則被切壞）。改用 jieba 官方的繁體詞典 dict.txt.big，
# 再補上一份股價用語。這份用語表依一般財經用語列出，沒有參考任何漲跌幅資料。
BIG_DICT_URL = "https://raw.githubusercontent.com/fxsjy/jieba/master/extra_dict/dict.txt.big"
BIG_DICT_SHA256 = "b16011275c42955ccd81fc1adecc93a59dbb7926af69d93fc95d4943d40f6aad"
FIN_TERMS = [
    "漲停", "跌停", "漲停板", "跌停板", "停板", "半根", "亮燈", "鎖住", "打開",
    "新高", "新低", "創新高", "創新低", "創高", "創低", "天價", "均線",
    "飆漲", "大漲", "上漲", "勁揚", "上揚", "走揚", "走高", "反彈", "噴出", "強彈", "齊揚", "價量齊揚",
    "大跌", "下跌", "重挫", "暴跌", "崩跌", "下挫", "走低", "回檔", "摜破", "殺低",
    "漲逾", "跌逾", "漲近", "跌近", "漲幅", "跌幅", "站上", "跌破", "突破", "攻上", "衝上",
    "翻紅", "翻黑", "收紅", "收黑", "填息", "貼息", "爆量", "量增", "量縮",
]


def big_dict_path() -> Path:
    """取得 jieba 繁體詞典；沒有就從 jieba 官方 repo 下載到 data/，並核對 SHA-256。"""
    import hashlib

    p = Path(os.environ.get("HK_JIEBA_DICT", DATA / "dict.txt.big"))
    if not p.exists():
        import urllib.request

        p.parent.mkdir(parents=True, exist_ok=True)
        print(f"下載 jieba 繁體詞典到 {p} …", flush=True)
        urllib.request.urlretrieve(BIG_DICT_URL, p)
    if hashlib.sha256(p.read_bytes()).hexdigest() != BIG_DICT_SHA256:
        raise SystemExit(f"{p} 的內容和預期不同，請刪除後重新下載：{BIG_DICT_URL}")
    return p


_tokenizers: dict = {}


def get_tokenizer(kind: str = "jieba", extra_terms: list[str] | None = None):
    """kind：jieba0＝預設詞典（初始版本的做法，僅供對照）；jieba＝繁體詞典＋股價用語；
    jieba+pat＝再加入 PAT-tree 詞組（extra_terms）。各自使用獨立的 Tokenizer，互不影響。"""
    if kind in _tokenizers:
        return _tokenizers[kind]
    import jieba

    jieba.setLogLevel(60)
    if kind == "jieba0":
        tk = jieba.Tokenizer()
    else:
        tk = jieba.Tokenizer(dictionary=str(big_dict_path()))
        for w in FIN_TERMS:
            tk.add_word(w)
        if kind == "jieba+pat":
            # 不指定詞頻，由 jieba 估計「剛好能成詞」的頻率（初始版本一律給 200000，會硬切出碎片）
            for w in extra_terms or []:
                tk.add_word(w)
    tk.initialize()
    _tokenizers[kind] = tk
    return tk


def jieba_tokens(s: str, kind: str = "jieba", extra_terms: list[str] | None = None) -> list[str]:
    tk = get_tokenizer(kind, extra_terms)
    toks = []
    for seg in _PUNCT.split(s):
        if seg:
            toks.extend(t for t in tk.lcut(seg, HMM=True) if t.strip())
    return toks


# ---------------------------------------------------------------- 評估指標
def knn_estimate(top_idx: np.ndarray, lib_ret: np.ndarray, k: int) -> np.ndarray:
    return lib_ret[top_idx[:, :k]].mean(axis=1)


_DISC = 1.0 / np.log2(np.arange(2, 12))      # 第 1–10 名的折扣


def _gain(nb: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """分級相關性：方向相同且幅度差 ≤1 個百分點 → 2；≤2 個百分點 → 1；其餘 0。"""
    same = np.sign(nb) == np.sign(actual)
    d = np.abs(nb - actual)
    return np.where(same & (d <= 0.01), 2.0, np.where(same & (d <= 0.02), 1.0, 0.0))


def ideal_dcg(lib_ret: np.ndarray, actual: np.ndarray, k: int = 10) -> np.ndarray:
    """每則查詢在整個文件庫中能排出的最佳 DCG@k。"""
    out = np.zeros(len(actual))
    cum = np.concatenate([[0.0], np.cumsum(_DISC[:k])])
    for sgn in (1, -1, 0):
        q = np.sign(actual) == sgn
        if not q.any():
            continue
        pool = np.sort(lib_ret[np.sign(lib_ret) == sgn])
        a = actual[q]
        cnt = lambda w: np.searchsorted(pool, a + w + 1e-12, "right") - np.searchsorted(pool, a - w - 1e-12, "left")
        n2 = np.minimum(cnt(0.01), k)
        n1 = np.minimum(cnt(0.02) - cnt(0.01), k - n2)
        out[q] = 2 * cum[n2] + (cum[n2 + n1] - cum[n2])
    return out


def metrics(est: np.ndarray, actual: np.ndarray, top_idx: np.ndarray, lib_ret: np.ndarray,
            k_prec: int = 10, tol: float = 0.02) -> dict:
    """est/actual 為小數報酬（0.05 = 5%）。

    MAE：推估值與實際值之平均絕對誤差（百分點）。k 越大推估值越接近全庫平均，MAE 會偏好大 k
    DirAcc：漲跌方向正確率（排除實際漲跌為 0 者）
    P@10：前 10 則中「方向相同且幅度差距在 tol 內」者之比例
    nDCG@10：前 10 則的排序品質（分級相關性見 _gain），不受 k 影響
    Spearman：推估值與實際值之等級相關
    """
    from scipy.stats import spearmanr

    nz = actual != 0
    dir_acc = float((np.sign(est[nz]) == np.sign(actual[nz])).mean())
    nb = lib_ret[top_idx[:, :k_prec]]
    rel = (np.sign(nb) == np.sign(actual[:, None])) & (np.abs(nb - actual[:, None]) <= tol)
    dcg = (_gain(nb, actual[:, None]) * _DISC[:nb.shape[1]]).sum(axis=1)
    idcg = ideal_dcg(lib_ret, actual, k_prec)
    ok = idcg > 0
    return {
        "MAE": float(np.abs(est - actual).mean() * 100),
        "DirAcc": dir_acc,
        f"P@{k_prec}": float(rel.mean()),
        f"nDCG@{k_prec}": float((dcg[ok] / idcg[ok]).mean()),
        "Spearman": float(spearmanr(est, actual).statistic) if np.std(est) > 0 else float("nan"),
    }


def per_query_abs_err(est: np.ndarray, actual: np.ndarray) -> np.ndarray:
    return np.abs(est - actual) * 100


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = SEED) -> tuple[float, float, float]:
    """成對 bootstrap：回傳 (mean(a-b), 95% CI 下界, 上界)。"""
    rng = np.random.default_rng(seed)
    d = a - b
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    m = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))
