"""步驟 2b（選用）：用預訓練句向量模型算出每則標題的向量，讓 02 多比較一個「預訓練模型」。

本專案的句向量（Word2Vec、LSA）都只用這批標題訓練，稠密檢索的表現可能被低估。
這支程式用現成的多語言模型（預設 BAAI/bge-m3）把遮蔽後的標題轉成向量，存成 emb_pretrained.npz；
02_retrieval.py 看到這個檔案，就會多跑一個「Pretrained|-」設定（沒有超參數，只在 dev 選 k）。

需要：pip install sentence-transformers
第一次執行會從 Hugging Face 下載模型（bge-m3 約 2.3 GB）；沒有 GPU 時，一萬多則標題約需 10–20 分鐘。

用法：python 02b_embed_pretrained.py [模型名稱]      之後重跑 02_retrieval.py、03_lexicon_index.py
"""
from __future__ import annotations

import sys

import numpy as np

from hk_utils import OUT, load_dataset

MODEL = sys.argv[1] if len(sys.argv) > 1 else "BAAI/bge-m3"

df = load_dataset("same")
df = df[df["masked"].str.len() >= 4]

from sentence_transformers import SentenceTransformer

model = SentenceTransformer(MODEL)
vec = model.encode(df["masked"].tolist(), batch_size=64, normalize_embeddings=True, show_progress_bar=True)
np.savez_compressed(OUT / "emb_pretrained.npz", id=df["id"].to_numpy(), vec=np.asarray(vec, dtype=np.float32), model=MODEL)
print(f"已儲存 {len(df)} 則標題的向量（{vec.shape[1]} 維）：{OUT / 'emb_pretrained.npz'}")
