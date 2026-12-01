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


_jieba_ready = False


def jieba_tokens(s: str, extra_terms: list[str] | None = None) -> list[str]:
    """jieba 斷詞；extra_terms 為 PAT-tree 擷取之詞組（加入使用者詞典）。"""
    global _jieba_ready
    import jieba

    if not _jieba_ready:
        jieba.setLogLevel(60)
        jieba.initialize()
        _jieba_ready = True
    if extra_terms:
        for t in extra_terms:
            jieba.add_word(t, freq=200000)
    toks = []
    for seg in _PUNCT.split(s):
        if seg:
            toks.extend(t for t in jieba.lcut(seg, HMM=True) if t.strip())
    return toks


# ---------------------------------------------------------------- 評估指標
def knn_estimate(top_idx: np.ndarray, lib_ret: np.ndarray, k: int) -> np.ndarray:
    return lib_ret[top_idx[:, :k]].mean(axis=1)


def metrics(est: np.ndarray, actual: np.ndarray, top_idx: np.ndarray, lib_ret: np.ndarray,
            k_prec: int = 10, tol: float = 0.02) -> dict:
    """est/actual 為小數報酬（0.05 = 5%）。

    MAE：推估值與實際值之平均絕對誤差（百分點）
    DirAcc：漲跌方向正確率（排除實際漲跌為 0 者）
    P@10：前 10 則中「方向相同且幅度差距在 tol 內」者之比例
    Spearman：推估值與實際值之等級相關
    """
    from scipy.stats import spearmanr

    nz = actual != 0
    dir_acc = float((np.sign(est[nz]) == np.sign(actual[nz])).mean())
    nb = lib_ret[top_idx[:, :k_prec]]
    rel = (np.sign(nb) == np.sign(actual[:, None])) & (np.abs(nb - actual[:, None]) <= tol)
    return {
        "MAE": float(np.abs(est - actual).mean() * 100),
        "DirAcc": dir_acc,
        f"P@{k_prec}": float(rel.mean()),
        "Spearman": float(spearmanr(est, actual).statistic),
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
