"""步驟 2：相似標題檢索實驗。

查詢 = 2025 年標題（已遮蔽公司名稱與數字）；文件庫 = 2024 年標題。
對每則查詢檢索最相似的 k 則歷史標題，以其當時漲跌幅之平均作為推估值，
用「推估值與實際漲跌幅的接近程度」評估檢索品質。

檢索模型：TF-IDF 向量空間模型、BM25、語言模型（Dirichlet / Jelinek-Mercer 平滑）、
          句向量（語料內訓練 Word2Vec 之 IDF 加權平均、LSA）、BM25+句向量融合（RRF）、
          BM25-RIW（本研究提出：以「報酬資訊量」篩選或加權索引詞，見 Index.riw）
斷詞：jieba 詞、字元 bigram、jieba+PAT-tree 詞組
流程：先在 2024 年內部切 dev（1–10 月為庫、11–12 月為查詢）挑超參數，再於 2025 年測試。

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

from hk_utils import OUT, SEED, char_ngrams, jieba_tokens, knn_estimate, metrics, paired_bootstrap, per_query_abs_err
from pat import extract_terms

ALIGN = sys.argv[1] if len(sys.argv) > 1 else "same"
RET = f"ret_{ALIGN}"
TOPK = 100
KS = [1, 3, 5, 10, 20, 50, 100]
rng = np.random.default_rng(SEED)

df = pd.read_csv(OUT / "dataset.csv", dtype={"code": str})
df = df[df[RET].notna() & df["masked"].notna() & (df["masked"].str.len() >= 4) & (df["is_template"] == 0) & (df["is_ipo"] == 0) & (df["is_market"] == 0)].reset_index(drop=True)
all_titles = pd.read_csv(OUT / "all_titles.csv")
train_text_2024 = all_titles[all_titles["year"] == 2024]["masked"].dropna().tolist()

# PAT-tree 詞組只用 2024 年文字擷取（不使用報酬、不看 2025 年）
pat_terms = extract_terms(train_text_2024, min_freq=15)
pat_long = [t for t in pat_terms if len(t) >= 2]

TOKENIZERS = {
    "jieba": lambda s: jieba_tokens(s),
    "bigram": lambda s: char_ngrams(s, 2),
}


def tokenize_all(texts: list[str], kind: str) -> list[list[str]]:
    if kind == "jieba+pat":
        jieba_tokens("初始化", extra_terms=pat_long)  # 將 PAT 詞組加入詞典
        return [jieba_tokens(s) for s in texts]
    return [TOKENIZERS[kind](s) for s in texts]


# 先做不含 PAT 詞組的 jieba 斷詞，再加入詞組（jieba 的詞典是全域狀態，順序不能反）
tok_cache: dict[str, list[list[str]]] = {}
w2v_corpus: dict[str, list[list[str]]] = {}
for kind in ("jieba", "bigram", "jieba+pat"):
    tok_cache[kind] = tokenize_all(df["masked"].tolist(), kind)
    w2v_corpus[kind] = tokenize_all(train_text_2024, kind)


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

    def __init__(self, lib_tok: list[list[str]], qry_tok: list[list[str]], lib_ret: np.ndarray | None = None):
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

    # --- BM25-RIW：mode="screen" 只保留 RIW>=tau 的索引詞；mode="weight" 以 RIW 取代 IDF
    def bm25_riw(self, k1: float = 1.2, b: float = 0.75, mode: str = "screen", tau: float = 2.0):
        r = self.riw()
        idf = np.log(1 + (self.n_d - self.df_t + 0.5) / (self.df_t + 0.5))
        tw = np.where(r >= tau, idf, 0.0) if mode == "screen" else np.where(r >= tau, r, 0.0)
        D = self.D.tocoo()
        denom = D.data + k1 * (1 - b + b * self.dl[D.row] / self.avgdl)
        w = tw[D.col] * D.data * (k1 + 1) / denom
        WT = sp.csr_matrix((w, (D.row, D.col)), shape=D.shape, dtype=np.float32).T.tocsr()
        Qb = (self.Q > 0).astype(np.float32)
        return lambda a, c: np.asarray((Qb[a:c] @ WT).todense(), dtype=np.float32)

    # --- TF-IDF 向量空間模型（sublinear tf，cosine）
    def tfidf(self):
        tf = TfidfTransformer(sublinear_tf=True, smooth_idf=True)
        Dn = tf.fit_transform(self.D)
        Qn = tf.transform(self.Q)
        DT = Dn.T.tocsr()
        return lambda a, b: np.asarray((Qn[a:b] @ DT).todense(), dtype=np.float32), (Dn, Qn)

    # --- Okapi BM25
    def bm25(self, k1: float = 1.2, b: float = 0.75):
        idf = np.log(1 + (self.n_d - self.df_t + 0.5) / (self.df_t + 0.5))
        D = self.D.tocoo()
        denom = D.data + k1 * (1 - b + b * self.dl[D.row] / self.avgdl)
        w = idf[D.col] * D.data * (k1 + 1) / denom
        W = sp.csr_matrix((w, (D.row, D.col)), shape=D.shape, dtype=np.float32)
        WT = W.T.tocsr()
        Qb = (self.Q > 0).astype(np.float32)
        return lambda a, c: np.asarray((Qb[a:c] @ WT).todense(), dtype=np.float32)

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

    # --- LSA 句向量
    def lsa(self, dim: int = 200):
        _, (Dn, Qn) = self.tfidf()
        svd = TruncatedSVD(n_components=min(dim, self.n_t - 1), random_state=SEED)
        Dv = normalize(svd.fit_transform(Dn)).astype(np.float32)
        Qv = normalize(svd.transform(Qn)).astype(np.float32)
        return lambda a, c: Qv[a:c] @ Dv.T

    # --- Word2Vec 句向量（IDF 加權平均）
    def w2v(self, corpus_tok: list[list[str]], dim: int = 100):
        from gensim.models import Word2Vec

        model = Word2Vec(corpus_tok, vector_size=dim, window=5, min_count=2, sg=1, epochs=30, seed=SEED, workers=1)
        vocab = self.cv.get_feature_names_out()
        E = np.zeros((self.n_t, dim), dtype=np.float32)
        for i, t in enumerate(vocab):
            if t in model.wv:
                E[i] = model.wv[t]
        idf = np.log((1 + self.n_d) / (1 + self.df_t)) + 1
        Wd = sp.diags(idf.astype(np.float32))
        Dv = normalize((self.D @ Wd) @ E).astype(np.float32)
        Qv = normalize((self.Q @ Wd) @ E).astype(np.float32)
        return lambda a, c: Qv[a:c] @ Dv.T


def rrf(fn_a, fn_b, k0: int = 60):
    """Reciprocal Rank Fusion：融合兩個模型的排名。"""
    def fn(a, c):
        Sa, Sb = fn_a(a, c), fn_b(a, c)
        ra = np.argsort(np.argsort(-Sa, axis=1), axis=1)
        rb = np.argsort(np.argsort(-Sb, axis=1), axis=1)
        return (1.0 / (k0 + ra + 1) + 1.0 / (k0 + rb + 1)).astype(np.float32)
    return fn


# ---------------------------------------------------------------- 實驗流程
def run_split(lib_mask: np.ndarray, qry_mask: np.ndarray, configs: list[dict], tag: str) -> tuple[list[dict], dict]:
    lib_ret = df.loc[lib_mask, RET].to_numpy()
    qry_ret = df.loc[qry_mask, RET].to_numpy()
    n_q, n_d = int(qry_mask.sum()), int(lib_mask.sum())
    results, tops = [], {}
    idx_cache: dict[str, Index] = {}
    for cfg in configs:
        tk = cfg["tok"]
        if tk not in idx_cache:
            lt = [t for t, m in zip(tok_cache[tk], lib_mask) if m]
            qt = [t for t, m in zip(tok_cache[tk], qry_mask) if m]
            idx_cache[tk] = Index(lt, qt, lib_ret)
        ix = idx_cache[tk]
        m = cfg["model"]
        if m == "tfidf":
            fn = ix.tfidf()[0]
        elif m == "bm25":
            fn = ix.bm25(cfg.get("k1", 1.2), cfg.get("b", 0.75))
        elif m == "lm_dir":
            fn = ix.lm_dirichlet(cfg.get("mu", 10.0))
        elif m == "lm_jm":
            fn = ix.lm_jm(cfg.get("lam", 0.5))
        elif m == "lsa":
            fn = ix.lsa(cfg.get("dim", 200))
        elif m == "w2v":
            fn = ix.w2v(w2v_corpus[tk], cfg.get("dim", 100))
        elif m == "bm25_riw":
            fn = ix.bm25_riw(cfg.get("k1", 1.2), cfg.get("b", 0.75), cfg.get("mode", "screen"), cfg.get("tau", 2.0))
        elif m == "rrf":
            fn = rrf(ix.bm25(cfg.get("k1", 1.2), cfg.get("b", 0.75)), ix.w2v(w2v_corpus[tk], cfg.get("dim", 100)))
        else:
            raise ValueError(m)
        top = topk_from_scores(fn, n_q, n_d)
        name = cfg["name"]
        tops[name] = top
        for k in KS:
            est = knn_estimate(top, lib_ret, k)
            r = metrics(est, qry_ret, top, lib_ret)
            results.append({"split": tag, "name": name, **{kk: v for kk, v in cfg.items() if kk != "name"}, "k": k, **r})
    # 基準：隨機抽取、全庫平均、猜 0
    top_rand = np.stack([rng.choice(n_d, size=TOPK, replace=False) for _ in range(n_q)]).astype(np.int32)
    tops["random"] = top_rand
    for k in KS:
        est = knn_estimate(top_rand, lib_ret, k)
        results.append({"split": tag, "name": "random", "model": "random", "tok": "-", "k": k, **metrics(est, qry_ret, top_rand, lib_ret)})
    for nm, val in (("lib_mean", float(lib_ret.mean())), ("zero", 0.0)):
        est = np.full(n_q, val)
        results.append({"split": tag, "name": nm, "model": nm, "tok": "-", "k": 0,
                        "MAE": float(np.abs(est - qry_ret).mean() * 100), "DirAcc": float((np.sign(val) == np.sign(qry_ret[qry_ret != 0])).mean()),
                        "P@10": np.nan, "Spearman": np.nan})
    return results, {"tops": tops, "lib_ret": lib_ret, "qry_ret": qry_ret}


y, md = df["year"].to_numpy(), (df["date"] // 100 % 100).to_numpy()
dev_lib, dev_qry = (y == 2024) & (md <= 10), (y == 2024) & (md >= 11)
te_lib, te_qry = (y == 2024), (y == 2025)
print(f"[{ALIGN}] dev: lib={dev_lib.sum()} qry={dev_qry.sum()} | test: lib={te_lib.sum()} qry={te_qry.sum()}", flush=True)

# --- 1. dev：挑超參數（以 jieba 斷詞）
grid = [{"name": "tfidf", "model": "tfidf", "tok": "jieba"}]
grid += [{"name": f"bm25_k{k1}_b{b}", "model": "bm25", "tok": "jieba", "k1": k1, "b": b} for k1 in (0.6, 1.2, 2.0) for b in (0.0, 0.4, 0.75)]
grid += [{"name": f"lmdir_mu{mu}", "model": "lm_dir", "tok": "jieba", "mu": mu} for mu in (1, 5, 10, 30, 100)]
grid += [{"name": f"lmjm_l{lam}", "model": "lm_jm", "tok": "jieba", "lam": lam} for lam in (0.1, 0.3, 0.5, 0.7, 0.9)]
grid += [{"name": f"lsa_{d}", "model": "lsa", "tok": "jieba", "dim": d} for d in (100, 200, 300)]
grid += [{"name": f"w2v_{d}", "model": "w2v", "tok": "jieba", "dim": d} for d in (100, 200)]
grid += [{"name": f"riw_{mode}_t{tau}", "model": "bm25_riw", "tok": "jieba", "k1": 1.2, "b": 0.75, "mode": mode, "tau": tau}
         for mode in ("screen", "weight") for tau in (1.0, 2.0, 3.0)]
dev_res, _ = run_split(dev_lib, dev_qry, grid, "dev")
dev = pd.DataFrame(dev_res)
dev.to_csv(OUT / f"retrieval_dev_{ALIGN}.csv", index=False)


def best_of(model: str) -> dict:
    sub = dev[dev["model"] == model]
    row = sub.loc[sub["MAE"].idxmin()]
    return row.to_dict()


best = {m: best_of(m) for m in ("tfidf", "bm25", "lm_dir", "lm_jm", "lsa", "w2v", "bm25_riw")}
print("dev best:", {m: (b["name"], int(b["k"]), round(b["MAE"], 4)) for m, b in best.items()}, flush=True)

# --- 2. test：以 dev 選出的超參數，在三種斷詞下跑 2025 年
final = []
for tk in ("jieba", "bigram", "jieba+pat"):
    final.append({"name": f"TF-IDF|{tk}", "model": "tfidf", "tok": tk})
    final.append({"name": f"BM25|{tk}", "model": "bm25", "tok": tk, "k1": float(best["bm25"]["k1"]), "b": float(best["bm25"]["b"])})
    final.append({"name": f"LM-Dirichlet|{tk}", "model": "lm_dir", "tok": tk, "mu": float(best["lm_dir"]["mu"])})
    final.append({"name": f"LM-JM|{tk}", "model": "lm_jm", "tok": tk, "lam": float(best["lm_jm"]["lam"])})
    final.append({"name": f"LSA|{tk}", "model": "lsa", "tok": tk, "dim": int(best["lsa"]["dim"])})
    final.append({"name": f"Word2Vec|{tk}", "model": "w2v", "tok": tk, "dim": int(best["w2v"]["dim"])})
    final.append({"name": f"BM25-RIW|{tk}", "model": "bm25_riw", "tok": tk, "k1": float(best["bm25"]["k1"]), "b": float(best["bm25"]["b"]),
                  "mode": best["bm25_riw"]["mode"], "tau": float(best["bm25_riw"]["tau"])})
    final.append({"name": f"BM25+W2V(RRF)|{tk}", "model": "rrf", "tok": tk, "k1": float(best["bm25"]["k1"]), "b": float(best["bm25"]["b"]), "dim": int(best["w2v"]["dim"])})
te_res, pack = run_split(te_lib, te_qry, final, "test")
te = pd.DataFrame(te_res)
te.to_csv(OUT / f"retrieval_test_{ALIGN}.csv", index=False)

# --- 3. 主結果表：各模型用 dev 選出的 k
k_of = {m: int(b["k"]) for m, b in best.items()}
k_of["rrf"] = k_of["bm25"]
k_of["random"] = k_of["bm25"]
main = te[(te["model"].isin(["lib_mean", "zero"])) | (te.apply(lambda r: r["k"] == k_of.get(r["model"], -1), axis=1))].copy()
main.to_csv(OUT / f"retrieval_main_{ALIGN}.csv", index=False)

# --- 4. 顯著性：各模型 vs 隨機基準、vs BM25（成對 bootstrap，逐查詢絕對誤差）
lib_ret, qry_ret, tops = pack["lib_ret"], pack["qry_ret"], pack["tops"]
name2model = {c["name"]: c["model"] for c in final}
name2model["random"] = "random"
err = {n: per_query_abs_err(knn_estimate(t, lib_ret, k_of[name2model[n]]), qry_ret) for n, t in tops.items()}
sig = []
for n in err:
    if n == "random":
        continue
    d, lo, hi = paired_bootstrap(err[n], err["random"])
    row = {"name": n, "MAE_minus_random": d, "ci_lo": lo, "ci_hi": hi}
    if n != "BM25|jieba" and "BM25|jieba" in err:
        d2, lo2, hi2 = paired_bootstrap(err[n], err["BM25|jieba"])
        row.update({"MAE_minus_bm25": d2, "ci2_lo": lo2, "ci2_hi": hi2})
    sig.append(row)
pd.DataFrame(sig).to_csv(OUT / f"retrieval_sig_{ALIGN}.csv", index=False)

np.savez_compressed(OUT / f"retrieval_tops_{ALIGN}.npz", lib_ret=lib_ret, qry_ret=qry_ret,
                    qry_id=df.loc[te_qry, "id"].to_numpy(), lib_id=df.loc[te_lib, "id"].to_numpy(),
                    **{"top__" + n: t for n, t in tops.items()})
json.dump({"k_of": k_of, "name2model": name2model}, open(OUT / f"retrieval_kof_{ALIGN}.json", "w"), ensure_ascii=False)

# --- 5. 檢索範例（簡報用）
q_df = df[te_qry].reset_index(drop=True)
l_df = df[te_lib].reset_index(drop=True)
ex_rows = []
pick = rng.choice(len(q_df), size=min(400, len(q_df)), replace=False)
for qi in pick:
    for name in ("BM25|jieba", "Word2Vec|jieba"):
        for rank, di in enumerate(tops[name][qi, :3]):
            ex_rows.append({"q_title": q_df.at[qi, "title"], "q_ret": q_df.at[qi, RET], "model": name, "rank": rank + 1,
                            "d_title": l_df.at[di, "title"], "d_ret": l_df.at[di, RET]})
pd.DataFrame(ex_rows).to_csv(OUT / f"retrieval_examples_{ALIGN}.csv", index=False)

json.dump({"align": ALIGN, "n_lib": int(te_lib.sum()), "n_qry": int(te_qry.sum()), "n_dev_lib": int(dev_lib.sum()), "n_dev_qry": int(dev_qry.sum()),
           "best": {m: {k: (v if not isinstance(v, (np.floating, np.integer)) else float(v)) for k, v in b.items() if k in ("name", "k", "MAE", "k1", "b", "mu", "lam", "dim", "mode", "tau")} for m, b in best.items()},
           "n_pat_terms": len(pat_long), "qry_ret_abs_mean_pct": float(np.abs(qry_ret).mean() * 100), "qry_up_share": float((qry_ret > 0).mean())},
          open(OUT / f"retrieval_meta_{ALIGN}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(main[["name", "k", "MAE", "DirAcc", "P@10", "Spearman"]].to_string(index=False))
