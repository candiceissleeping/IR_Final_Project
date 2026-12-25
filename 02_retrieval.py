"""步驟 2：相似標題檢索實驗。

查詢 = 2025 年標題（已遮蔽公司名稱與數字、移除欄目標籤）；文件庫 = 2024 年標題。
對每則查詢檢索最相似的 k 則歷史標題，以其當時漲跌幅之平均作為推估值，
用「推估值與實際漲跌幅的接近程度」和「前 10 則的排序品質」評估檢索品質。

檢索模型：TF-IDF 向量空間模型、BM25、語言模型（Dirichlet / Jelinek-Mercer 平滑）、
          句向量（語料內訓練 Word2Vec 之 IDF 加權平均、LSA）、BM25+句向量融合（RRF）、
          BM25-RIW（本研究提出：以「報酬資訊量」篩選或加權索引詞，見 Index.riw）
斷詞：jieba（繁體詞典＋股價用語）、字元 bigram、jieba+PAT-tree 詞組；jieba0（預設詞典）僅供對照
流程：
  1. dev（2024 年 1–10 月為庫、11–12 月為查詢）：每個「模型 × 斷詞」各自挑超參數與 k
  2. 以 dev 的 MAE 選出一個主要設定（SELECTED），寫進 retrieval_meta；之後的混合法都用它
  3. test（2024 年為庫、2025 年為查詢）：每個設定只跑一次，不再依測試結果挑選

用法：python 02_retrieval.py [same|react]
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.preprocessing import normalize

from hk_utils import (OUT, SEED, char_ngrams, jieba_tokens, knn_estimate, load_all_titles, load_dataset, metrics,
                      paired_bootstrap, per_query_abs_err)
from pat import extract_terms

ALIGN = sys.argv[1] if len(sys.argv) > 1 else "same"
TOPK = 500
KS = [1, 3, 5, 10, 20, 50, 100, 200, 500]
TOKS = ("jieba", "bigram", "jieba+pat", "jieba0")
MODELS = ("tfidf", "bm25", "lm_dir", "lm_jm", "lsa", "w2v", "bm25_riw", "rrf")
LABEL = {"tfidf": "TF-IDF", "bm25": "BM25", "lm_dir": "LM-Dirichlet", "lm_jm": "LM-JM", "lsa": "LSA", "w2v": "Word2Vec",
         "bm25_riw": "BM25-RIW", "rrf": "BM25+W2V(RRF)", "pretrained": "Pretrained"}
PARAMS = ("k1", "b", "mu", "lam", "dim", "mode", "tau")
LSA_DIMS = (10, 20, 30, 50, 100, 200, 300)
rng = np.random.default_rng(SEED)

df = load_dataset(ALIGN)
df = df[df["ret"].notna() & (df["masked"].str.len() >= 4)].reset_index(drop=True)
train_text_2024 = load_all_titles().query("year == 2024")["masked"].tolist()

# PAT-tree 詞組只用 2024 年文字擷取（不使用報酬、不看 2025 年）
pat_long = [t for t in extract_terms(train_text_2024, min_freq=15) if len(t) >= 2]


def tokenize_all(texts: list[str], kind: str) -> list[list[str]]:
    if kind == "bigram":
        return [char_ngrams(s, 2) for s in texts]
    return [jieba_tokens(s, kind, pat_long) for s in texts]


tok_cache = {kind: tokenize_all(df["masked"].tolist(), kind) for kind in TOKS}
w2v_corpus = {kind: tokenize_all(train_text_2024, kind) for kind in TOKS}
_w2v_models: dict = {}

# （選用）預訓練句向量：有 02b 產生的 emb_pretrained.npz 才會加入比較
EMB = None
if (OUT / "emb_pretrained.npz").exists():
    _z = np.load(OUT / "emb_pretrained.npz")
    _pos = pd.Series(np.arange(len(_z["id"])), index=_z["id"]).reindex(df["id"])
    assert _pos.notna().all(), "emb_pretrained.npz 和目前的資料集不一致，請重跑 02b_embed_pretrained.py"
    EMB = _z["vec"][_pos.to_numpy(int)]
    print("加入預訓練句向量：", str(_z["model"]), EMB.shape, flush=True)


def w2v_model(tok: str, dim: int):
    """Word2Vec 只用 2024 年標題文字訓練（不含報酬）；同一設定只訓練一次。"""
    if (tok, dim) not in _w2v_models:
        from gensim.models import Word2Vec

        _w2v_models[tok, dim] = Word2Vec(w2v_corpus[tok], vector_size=dim, window=5, min_count=2, sg=1, epochs=30, seed=SEED, workers=1).wv
    return _w2v_models[tok, dim]


# ---------------------------------------------------------------- 檢索模型
def topk_from_scores(score_fn, n_q: int, n_d: int, k: int = TOPK, batch: int = 1000) -> np.ndarray:
    out = np.empty((n_q, min(k, n_d)), dtype=np.int32)
    for s in range(0, n_q, batch):
        S = score_fn(s, min(s + batch, n_q))
        # 同分時以隨機微擾打破，避免偏向文件編號
        S = S + rng.random(S.shape, dtype=np.float32) * 1e-6
        kk = out.shape[1]
        part = np.argpartition(-S, kk - 1, axis=1)[:, :kk]
        order = np.argsort(-np.take_along_axis(S, part, axis=1), axis=1)
        out[s:s + S.shape[0]] = np.take_along_axis(part, order, axis=1)
    return out


class Index:
    """以文件庫 token 建立稀疏索引，提供各檢索模型的分數。"""

    def __init__(self, lib_tok: list[list[str]], qry_tok: list[list[str]], lib_ret: np.ndarray, tok: str):
        self.tok = tok
        self.cv = CountVectorizer(analyzer=lambda x: x, min_df=1)
        self.D = self.cv.fit_transform(lib_tok).astype(np.float32).tocsr()
        self.Q = self.cv.transform(qry_tok).astype(np.float32).tocsr()
        self.n_d, self.n_t = self.D.shape
        self.dl = np.asarray(self.D.sum(axis=1)).ravel()
        self.avgdl = float(self.dl.mean())
        self.df_t = np.asarray((self.D > 0).sum(axis=0)).ravel()
        self.cf = np.asarray(self.D.sum(axis=0)).ravel()
        self.p_c = self.cf / self.cf.sum()
        self.ql = np.asarray(self.Q.sum(axis=1)).ravel()
        self.lib_ret = lib_ret
        self._lsa = None

    # --- 報酬資訊量（Return-Informativeness Weight, RIW）
    #     對每個索引詞 t：含 t 的文件庫標題之平均漲跌幅，與全庫平均的差距（以 t 統計量衡量）。
    #     只用文件庫（歷史）的報酬計算，查詢年度的報酬完全不參與。
    def riw(self, min_df: int = 5) -> np.ndarray:
        B = (self.D > 0).astype(np.float32)
        n = self.df_t.astype(np.float64)
        mean_t = np.asarray(B.T @ self.lib_ret).ravel() / np.maximum(n, 1)
        m0, sd0 = float(self.lib_ret.mean()), float(self.lib_ret.std())
        t = np.abs(mean_t - m0) / (sd0 / np.sqrt(np.maximum(n, 1)))
        t[n < min_df] = 0.0
        return t

    def _bm25_matrix(self, term_w: np.ndarray, k1: float, b: float):
        D = self.D.tocoo()
        denom = D.data + k1 * (1 - b + b * self.dl[D.row] / self.avgdl)
        w = term_w[D.col] * D.data * (k1 + 1) / denom
        WT = sp.csr_matrix((w, (D.row, D.col)), shape=D.shape, dtype=np.float32).T.tocsr()
        Qb = (self.Q > 0).astype(np.float32)
        return lambda a, c: np.asarray((Qb[a:c] @ WT).todense(), dtype=np.float32)

    # --- Okapi BM25
    def bm25(self, k1: float = 1.2, b: float = 0.75):
        return self._bm25_matrix(np.log(1 + (self.n_d - self.df_t + 0.5) / (self.df_t + 0.5)), k1, b)

    # --- BM25-RIW：mode="screen" 只保留 RIW>=tau 的索引詞；mode="weight" 以 RIW 取代 IDF
    def bm25_riw(self, k1: float = 1.2, b: float = 0.75, mode: str = "screen", tau: float = 2.0):
        r = self.riw()
        idf = np.log(1 + (self.n_d - self.df_t + 0.5) / (self.df_t + 0.5))
        return self._bm25_matrix(np.where(r >= tau, idf if mode == "screen" else r, 0.0), k1, b)

    # --- TF-IDF 向量空間模型（sublinear tf，cosine）
    def tfidf(self):
        tf = TfidfTransformer(sublinear_tf=True, smooth_idf=True)
        Dn = tf.fit_transform(self.D)
        Qn = tf.transform(self.Q)
        DT = Dn.T.tocsr()
        return lambda a, b: np.asarray((Qn[a:b] @ DT).todense(), dtype=np.float32), (Dn, Qn)

    # --- 語言模型：Query Likelihood + Dirichlet 平滑
    def lm_dirichlet(self, mu: float = 10.0):
        D = self.D.tocoo()
        w = np.log1p(D.data / (mu * self.p_c[D.col]))
        WT = sp.csr_matrix((w, (D.row, D.col)), shape=D.shape, dtype=np.float32).T.tocsr()
        len_term = np.log(mu / (self.dl + mu)).astype(np.float32)
        ql = self.ql.astype(np.float32)
        return lambda a, c: np.asarray((self.Q[a:c] @ WT).todense(), dtype=np.float32) + ql[a:c, None] * len_term[None, :]

    # --- 語言模型：Query Likelihood + Jelinek-Mercer 平滑
    def lm_jm(self, lam: float = 0.5):
        D = self.D.tocoo()
        w = np.log1p(((1 - lam) * D.data / np.maximum(self.dl[D.row], 1)) / (lam * self.p_c[D.col]))
        WT = sp.csr_matrix((w, (D.row, D.col)), shape=D.shape, dtype=np.float32).T.tocsr()
        return lambda a, c: np.asarray((self.Q[a:c] @ WT).todense(), dtype=np.float32)

    # --- LSA 句向量：以最大維度做一次 SVD，較小的維度取前幾個成分
    def lsa(self, dim: int = 200):
        if self._lsa is None:
            _, (Dn, Qn) = self.tfidf()
            svd = TruncatedSVD(n_components=min(max(LSA_DIMS), self.n_t - 1, self.n_d - 1), random_state=SEED)
            self._lsa = (svd.fit_transform(Dn), svd.transform(Qn))
        Dv = normalize(self._lsa[0][:, :dim]).astype(np.float32)
        Qv = normalize(self._lsa[1][:, :dim]).astype(np.float32)
        return lambda a, c: Qv[a:c] @ Dv.T

    # --- Word2Vec 句向量（IDF 加權平均）
    def w2v(self, dim: int = 100):
        wv = w2v_model(self.tok, dim)
        E = np.zeros((self.n_t, dim), dtype=np.float32)
        for i, t in enumerate(self.cv.get_feature_names_out()):
            if t in wv:
                E[i] = wv[t]
        idf = np.log((1 + self.n_d) / (1 + self.df_t)) + 1
        Wd = sp.diags(idf.astype(np.float32))
        Dv = normalize((self.D @ Wd) @ E).astype(np.float32)
        Qv = normalize((self.Q @ Wd) @ E).astype(np.float32)
        return lambda a, c: Qv[a:c] @ Dv.T

    def scorer(self, cfg: dict):
        m = cfg["model"]
        if m == "tfidf":
            return self.tfidf()[0]
        if m == "bm25":
            return self.bm25(cfg["k1"], cfg["b"])
        if m == "lm_dir":
            return self.lm_dirichlet(cfg["mu"])
        if m == "lm_jm":
            return self.lm_jm(cfg["lam"])
        if m == "lsa":
            return self.lsa(int(cfg["dim"]))
        if m == "w2v":
            return self.w2v(int(cfg["dim"]))
        if m == "bm25_riw":
            return self.bm25_riw(cfg["k1"], cfg["b"], cfg["mode"], cfg["tau"])
        if m == "rrf":
            return rrf(self.bm25(cfg["k1"], cfg["b"]), self.w2v(int(cfg["dim"])))
        raise ValueError(m)


def rrf(fn_a, fn_b, k0: int = 60):
    """Reciprocal Rank Fusion：融合兩個模型的排名。"""
    def fn(a, c):
        Sa, Sb = fn_a(a, c), fn_b(a, c)
        ra = np.argsort(np.argsort(-Sa, axis=1), axis=1)
        rb = np.argsort(np.argsort(-Sb, axis=1), axis=1)
        return (1.0 / (k0 + ra + 1) + 1.0 / (k0 + rb + 1)).astype(np.float32)
    return fn


# ---------------------------------------------------------------- 實驗流程
class Split:
    def __init__(self, lib_mask: np.ndarray, qry_mask: np.ndarray, tag: str):
        self.lib_mask, self.qry_mask, self.tag = lib_mask, qry_mask, tag
        self.lib_ret = df.loc[lib_mask, "ret"].to_numpy()
        self.qry_ret = df.loc[qry_mask, "ret"].to_numpy()
        self.n_q, self.n_d = int(qry_mask.sum()), int(lib_mask.sum())
        self.idx: dict[str, Index] = {}
        self.rows: list[dict] = []

    def index(self, tok: str) -> Index:
        if tok not in self.idx:
            lt = [t for t, m in zip(tok_cache[tok], self.lib_mask) if m]
            qt = [t for t, m in zip(tok_cache[tok], self.qry_mask) if m]
            self.idx[tok] = Index(lt, qt, self.lib_ret, tok)
        return self.idx[tok]

    def run(self, cfg: dict) -> np.ndarray:
        """跑一個設定，記錄各個 k 的指標，回傳前 TOPK 名。"""
        if cfg["model"] == "pretrained":
            Qv, Dv = EMB[self.qry_mask], EMB[self.lib_mask]
            fn = lambda a, c: Qv[a:c] @ Dv.T
        else:
            fn = self.index(cfg["tok"]).scorer(cfg)
        top = topk_from_scores(fn, self.n_q, self.n_d)
        self.record(cfg, top)
        return top

    def record(self, cfg: dict, top: np.ndarray) -> None:
        for k in KS:
            if k > top.shape[1]:
                continue
            est = knn_estimate(top, self.lib_ret, k)
            self.rows.append({"split": self.tag, **cfg, "k": k, **metrics(est, self.qry_ret, top, self.lib_ret)})

    def constant(self, name: str, val: float) -> None:
        a = self.qry_ret
        self.rows.append({"split": self.tag, "name": name, "model": name, "tok": "-", "k": 0, "MAE": float(np.abs(val - a).mean() * 100),
                          "DirAcc": float((np.sign(val) == np.sign(a[a != 0])).mean()) if val != 0 else np.nan})

    def baselines(self) -> np.ndarray:
        top_rand = np.stack([rng.choice(self.n_d, size=min(TOPK, self.n_d), replace=False) for _ in range(self.n_q)]).astype(np.int32)
        self.record({"name": "random", "model": "random", "tok": "-"}, top_rand)
        self.constant("lib_mean", float(self.lib_ret.mean()))
        self.constant("lib_median", float(np.median(self.lib_ret)))
        self.constant("zero", 0.0)
        return top_rand

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


def name_of(model: str, tok: str) -> str:
    return f"{LABEL[model]}|{tok}"


def grid(tok: str) -> list[dict]:
    """超參數範圍。初始版本的最佳值多落在範圍邊界，這裡把每個參數都往兩側延伸。
    b=0（不做長度正規化）是參數本身的下限：標題長度都差不多，dev 常選到它。"""
    g = [{"model": "tfidf"}]
    g += [{"model": "bm25", "k1": k1, "b": b} for k1 in (0.1, 0.2, 0.4, 0.8, 1.2, 2.0, 3.0, 5.0) for b in (0.0, 0.25, 0.5, 0.75, 1.0)]
    g += [{"model": "lm_dir", "mu": mu} for mu in (0.1, 0.3, 1, 3, 10, 30, 100, 300)]
    g += [{"model": "lm_jm", "lam": lam} for lam in (0.01, 0.02, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95)]
    g += [{"model": "lsa", "dim": d} for d in LSA_DIMS]
    g += [{"model": "w2v", "dim": d} for d in (25, 50, 100, 200)]
    return [{"name": name_of(c["model"], tok), "tok": tok, **c} for c in g]


def best_row(frame: pd.DataFrame, model: str, tok: str) -> dict:
    sub = frame[(frame["model"] == model) & (frame["tok"] == tok)]
    return sub.loc[sub["MAE"].idxmin()].to_dict()


def params_of(row: dict) -> dict:
    return {p: (row[p] if p == "mode" else float(row[p])) for p in PARAMS if p in row and pd.notna(row[p])}


y, md = df["year"].to_numpy(), (df["date"] // 100 % 100).to_numpy()
dev_lib, dev_qry = (y == 2024) & (md <= 10), (y == 2024) & (md >= 11)
te_lib, te_qry = (y == 2024), (y == 2025)
print(f"[{ALIGN}] dev: lib={dev_lib.sum()} qry={dev_qry.sum()} | test: lib={te_lib.sum()} qry={te_qry.sum()}", flush=True)

# --- 1. dev：每個「模型 × 斷詞」各自挑超參數與 k
dev_split = Split(dev_lib, dev_qry, "dev")
best: dict[str, dict] = {}
for tok in TOKS:
    for cfg in grid(tok):
        dev_split.run(cfg)
    d = dev_split.frame()
    for m in ("tfidf", "bm25", "lm_dir", "lm_jm", "lsa", "w2v"):
        best[name_of(m, tok)] = best_row(d, m, tok)
    # BM25-RIW 與 RRF 沿用同一種斷詞下 BM25（及 Word2Vec）在 dev 選出的參數，dev 與 test 一致
    bm, wv = params_of(best[name_of("bm25", tok)]), params_of(best[name_of("w2v", tok)])
    for mode in ("screen", "weight"):
        for tau in (0.0, 0.5, 1.0, 2.0, 3.0, 4.0):
            dev_split.run({"name": name_of("bm25_riw", tok), "tok": tok, "model": "bm25_riw", **bm, "mode": mode, "tau": tau})
    dev_split.run({"name": name_of("rrf", tok), "tok": tok, "model": "rrf", **bm, **wv})
    d = dev_split.frame()
    for m in ("bm25_riw", "rrf"):
        best[name_of(m, tok)] = best_row(d, m, tok)
    print(f"dev {tok} 完成", flush=True)
if EMB is not None:
    dev_split.run({"name": name_of("pretrained", "-"), "tok": "-", "model": "pretrained"})
    best[name_of("pretrained", "-")] = best_row(dev_split.frame(), "pretrained", "-")
dev_split.baselines()
dev = dev_split.frame()
dev.to_csv(OUT / f"retrieval_dev_{ALIGN}.csv", index=False)

# --- 2. 以 dev 的 MAE 選出主要設定（jieba0 只是對照，不參加）
cand = {n: b for n, b in best.items() if b["tok"] != "jieba0"}
SELECTED = min(cand, key=lambda n: cand[n]["MAE"])
k_of = {n: int(b["k"]) for n, b in best.items()}
k_of["random"] = k_of[SELECTED]
print("dev 選出：", SELECTED, "k =", k_of[SELECTED], "MAE =", round(best[SELECTED]["MAE"], 4), flush=True)

# --- 3. test：每個設定用 dev 選出的超參數各跑一次
KEEP_TOPS = {SELECTED, "BM25|jieba", "LM-Dirichlet|bigram", "Word2Vec|jieba"}
te_split = Split(te_lib, te_qry, "test")
lib_ret, qry_ret = te_split.lib_ret, te_split.qry_ret
est, est10, tops, top3 = {}, {}, {}, {}
for name, b in best.items():
    top = te_split.run({"name": name, "tok": b["tok"], "model": b["model"], **params_of(b)})
    est[name], est10[name] = knn_estimate(top, lib_ret, k_of[name]), knn_estimate(top, lib_ret, 10)
    top3[name] = top[:, :3].copy()
    if name in KEEP_TOPS:
        tops[name] = top[:, :max(k_of[name], 10)].copy()
    del top
top_rand = te_split.baselines()
est["random"], est10["random"] = knn_estimate(top_rand, lib_ret, k_of["random"]), knn_estimate(top_rand, lib_ret, 10)
te = te_split.frame()
te.to_csv(OUT / f"retrieval_test_{ALIGN}.csv", index=False)

# --- 4. 主結果表：各設定用 dev 選出的 k
main = te[(te["k"] == 0) | (te["k"] == te["name"].map(k_of))].copy()
main.insert(2, "selected", (main["name"] == SELECTED).astype(int))
main.to_csv(OUT / f"retrieval_main_{ALIGN}.csv", index=False)

# --- 5. 顯著性（成對 bootstrap，逐查詢絕對誤差）：vs 猜 0、vs 全庫中位數、vs 隨機抽取、vs BM25|jieba
err = {n: per_query_abs_err(e, qry_ret) for n, e in est.items()}
ref = {"zero": per_query_abs_err(np.zeros_like(qry_ret), qry_ret),
       "lib_median": per_query_abs_err(np.full_like(qry_ret, np.median(lib_ret)), qry_ret),
       "random": err["random"], "bm25": err["BM25|jieba"]}
sig = []
for n in err:
    if n == "random":
        continue
    row = {"name": n}
    for r, e in ref.items():
        if r == "bm25" and n == "BM25|jieba":
            continue
        d, lo, hi = paired_bootstrap(err[n], e)
        row |= {f"MAE_minus_{r}": d, f"{r}_lo": lo, f"{r}_hi": hi}
    sig.append(row)
pd.DataFrame(sig).to_csv(OUT / f"retrieval_sig_{ALIGN}.csv", index=False)

qry_id, lib_id = df.loc[te_qry, "id"].to_numpy(), df.loc[te_lib, "id"].to_numpy()
# 各設定的推估值（03 的子集分析與混合法使用）；前 k 名只保留少數設定，供 05 比較文件庫
np.savez_compressed(OUT / f"retrieval_est_{ALIGN}.npz", qry_ret=qry_ret, qry_id=qry_id, lib_mean=lib_ret.mean(), lib_median=np.median(lib_ret),
                    **{"est__" + n: e for n, e in est.items()}, **{"est10__" + n: e for n, e in est10.items()})
np.savez_compressed(OUT / f"retrieval_tops_{ALIGN}.npz", lib_ret=lib_ret, qry_ret=qry_ret, qry_id=qry_id, lib_id=lib_id,
                    **{"top__" + n: t for n, t in tops.items()})
json.dump({"k_of": k_of, "selected": SELECTED}, open(OUT / f"retrieval_kof_{ALIGN}.json", "w"), ensure_ascii=False)

# --- 6. 檢索範例
q_df = df[te_qry].reset_index(drop=True)
l_df = df[te_lib].reset_index(drop=True)
ex_rows = []
for qi in rng.choice(len(q_df), size=min(400, len(q_df)), replace=False):
    for name in dict.fromkeys((SELECTED, "BM25|jieba", "Word2Vec|jieba")):
        for rank, di in enumerate(top3[name][qi]):
            ex_rows.append({"q_title": q_df.at[qi, "title"], "q_ret": q_df.at[qi, "ret"], "model": name, "rank": rank + 1,
                            "d_title": l_df.at[di, "title"], "d_ret": l_df.at[di, "ret"]})
pd.DataFrame(ex_rows).to_csv(OUT / f"retrieval_examples_{ALIGN}.csv", index=False)

clean = lambda v: v.item() if isinstance(v, np.generic) else v
json.dump({"align": ALIGN, "n_lib": int(te_lib.sum()), "n_qry": int(te_qry.sum()), "n_dev_lib": int(dev_lib.sum()), "n_dev_qry": int(dev_qry.sum()),
           "selected": SELECTED, "selected_dev_MAE": float(best[SELECTED]["MAE"]),
           "best": {n: {k: clean(v) for k, v in b.items() if k in ("k", "MAE", "nDCG@10", *PARAMS) and pd.notna(v)} for n, b in best.items()},
           "n_pat_terms": len(pat_long), "qry_ret_abs_mean_pct": float(np.abs(qry_ret).mean() * 100), "qry_up_share": float((qry_ret > 0).mean())},
          open(OUT / f"retrieval_meta_{ALIGN}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(main[["name", "selected", "k", "MAE", "DirAcc", "P@10", "nDCG@10", "Spearman"]].to_string(index=False))
