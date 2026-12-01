"""PAT-tree 式中文關鍵詞擷取（Chien, Huang & Chien, 1997 的判準，以 n-gram 統計實作）。

Chien 等人 (1997) 以 PAT tree 儲存所有 semi-infinite string，據以取得任意字串的頻率與前後文分布，
再用兩個判準挑出「完整詞組」：
  (1) 關聯強度（association norm）：字串與其較短子字串的頻率差距 —— 若較短子字串幾乎只出現在
      某個較長字串內，該子字串不完整，應保留較長者；
  (2) 前後文獨立性（context independency）：完整詞組的左、右鄰接字應該多樣，不被單一字主導。
本實作用雜湊表統計 1..max_len 的 n-gram 頻率與左右鄰接字分布，取得與 PAT tree 相同的統計量。
"""
from __future__ import annotations

from collections import Counter, defaultdict

from hk_utils import _PUNCT


def extract_terms(texts: list[str], min_freq: int = 20, max_len: int = 6,
                  max_ctx_share: float = 0.85, subsume_ratio: float = 0.9) -> dict[str, int]:
    freq: Counter = Counter()
    left: dict[str, Counter] = defaultdict(Counter)
    right: dict[str, Counter] = defaultdict(Counter)
    for s in texts:
        for seg in _PUNCT.split(s):
            L = len(seg)
            for n in range(1, max_len + 1):
                for i in range(L - n + 1):
                    g = seg[i:i + n]
                    freq[g] += 1
                    if n >= 2:
                        left[g][seg[i - 1] if i > 0 else "^"] += 1
                        right[g][seg[i + n] if i + n < L else "$"] += 1
    cand = {g: f for g, f in freq.items() if len(g) >= 2 and f >= min_freq}

    def independent(g: str) -> bool:
        f = cand[g]
        for ctx in (left[g], right[g]):
            # 邊界（^ / $）視為獨立的前後文
            top = max((c for ch, c in ctx.items() if ch not in "^$"), default=0)
            if top / f > max_ctx_share:
                return False
        return True

    kept = {g: f for g, f in cand.items() if independent(g)}
    # 關聯強度：被較長詞組「吃掉」的子字串不保留
    out = {}
    for g, f in kept.items():
        subsumed = False
        for ch, c in left[g].items():
            if ch not in "^$" and c / f >= subsume_ratio and (ch + g) in cand:
                subsumed = True
        for ch, c in right[g].items():
            if ch not in "^$" and c / f >= subsume_ratio and (g + ch) in cand:
                subsumed = True
        if not subsumed:
            out[g] = f
    return out
