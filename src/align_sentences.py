"""Gióng hàng câu (sentence alignment) giữa bài Ê Đê và bài tiếng Việt tương ứng.

Ý tưởng: bài Ê Đê của VOV4 nhiều khả năng được dịch từ tin tiếng Việt cùng đài.
Nếu tìm được bài gốc, ta có cặp câu THẬT thay vì để LLM tự "dịch" (xem README).
(Giả định này PHẢI được kiểm chứng bằng cách đọc thử vài cặp bài.)

Thuật toán: quy hoạch động kiểu Gale–Church (so độ dài ký tự) + thưởng khi hai
câu có chung "mỏ neo" (số, tên riêng sau khi bỏ dấu). Hỗ trợ bead 1-1, 1-0, 0-1,
2-1, 1-2, 2-2. Kết quả có cột `cost` và `needs_review`; BẮT BUỘC người đọc kiểm tra
các dòng needs_review trước khi dùng.

Chạy:
  python src/align_sentences.py --ede data/raw/ede_sentences.csv \
      --vi data/raw/vi_sentences.csv --pairs data/sources/url_pairs.csv \
      --out data/aligned/aligned_v1.csv
(file câu có cột: article_id,url,sent_idx,text — do scraper.py tạo ra)
"""
import argparse
import math
import os
import re
import sys
import unicodedata

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils import normalize_text, short_hash  # noqa: E402

BEADS = {  # (số câu Ê Đê, số câu Việt): xác suất tiên nghiệm (Gale & Church 1993)
    (1, 1): 0.89, (1, 0): 0.0099, (0, 1): 0.0099, (2, 1): 0.089, (1, 2): 0.089, (2, 2): 0.011,
}
S2 = 6.8            # phương sai ký tự của Gale–Church
ANCHOR_BONUS = 1.5  # mỗi mỏ neo chung giảm chi phí bấy nhiêu (tối đa 3 mỏ neo)
REVIEW_COST = 4.0   # chi phí trên mỗi bead vượt ngưỡng này -> cần người kiểm tra
_MAP = str.maketrans({"ƀ": "b", "Ƀ": "B", "đ": "d", "Đ": "D"})


def strip_marks(s: str) -> str:
    s = s.translate(_MAP)
    s = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def anchors(sentence: str) -> set:
    """Số và tên riêng (từ viết hoa không đứng đầu câu), đã bỏ dấu, chữ thường."""
    toks = re.findall(r"[\w\u0300-\u036f/%.,-]+", sentence)
    out = set()
    for i, t in enumerate(toks):
        core = t.strip(".,-")
        if re.fullmatch(r"\d[\d.,/%-]*", core):
            out.add(core)
        elif i > 0 and len(core) >= 3 and core[0].isupper() and not core.isupper():
            out.add(strip_marks(core).lower())
    return out


def _length_cost(l1: int, l2: int, c: float) -> float:
    if l1 == 0 and l2 == 0:
        return 0.0
    if l1 == 0 or l2 == 0:
        return 6.0  # phạt cố định cho bead 1-0 / 0-1 (cộng thêm prior bên dưới)
    delta = (l2 - l1 * c) / math.sqrt(max(l1, 1) * S2)
    prob = max(math.erfc(abs(delta) / math.sqrt(2)), 1e-12)
    return -math.log(prob)


def align(ede: list, vi: list):
    """Trả về list (i0, i1, j0, j1, cost): câu Ê Đê [i0,i1) <-> câu Việt [j0,j1)."""
    n, m = len(ede), len(vi)
    le = [len(s) for s in ede]
    lv = [len(s) for s in vi]
    c = (sum(lv) / max(sum(le), 1)) or 1.0
    ae = [anchors(s) for s in ede]
    av = [anchors(s) for s in vi]
    INF = float("inf")
    D = [[INF] * (m + 1) for _ in range(n + 1)]
    back = [[None] * (m + 1) for _ in range(n + 1)]
    D[0][0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            if D[i][j] == INF:
                continue
            for (di, dj), prior in BEADS.items():
                ni, nj = i + di, j + dj
                if ni > n or nj > m:
                    continue
                l1, l2 = sum(le[i:ni]), sum(lv[j:nj])
                cost = _length_cost(l1, l2, c) - math.log(prior)
                if di and dj:
                    ea = set().union(*ae[i:ni])
                    va = set().union(*av[j:nj])
                    cost -= ANCHOR_BONUS * min(3, len(ea & va))
                if D[i][j] + cost < D[ni][nj]:
                    D[ni][nj] = D[i][j] + cost
                    back[ni][nj] = (i, j, cost)
    beads, i, j = [], n, m
    while (i, j) != (0, 0):
        pi, pj, cost = back[i][j]
        beads.append((pi, i, pj, j, cost))
        i, j = pi, pj
    return beads[::-1]


def read_article_sentences(path: str) -> dict:
    df = pd.read_csv(path)
    out = {}
    for url, g in df.groupby("url", sort=False):
        g = g.sort_values("sent_idx")
        out[url] = [normalize_text(t) for t in g["text"]]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ede", required=True)
    ap.add_argument("--vi", required=True)
    ap.add_argument("--pairs", default="data/sources/url_pairs.csv")
    ap.add_argument("--out", default="data/aligned/aligned_v1.csv")
    a = ap.parse_args()

    ede_docs, vi_docs = read_article_sentences(a.ede), read_article_sentences(a.vi)
    pairs = pd.read_csv(a.pairs, comment="#")
    rows = []
    for _, p in pairs.iterrows():
        if p.ede_url not in ede_docs or p.vi_url not in vi_docs:
            print(f"[bỏ qua] thiếu bài: {p.ede_url} / {p.vi_url}")
            continue
        es, vs = ede_docs[p.ede_url], vi_docs[p.vi_url]
        doc_id = short_hash(p.ede_url)
        for (i0, i1, j0, j1, cost) in align(es, vs):
            if i1 == i0 or j1 == j0:
                continue  # bỏ bead 1-0 / 0-1 (không có cặp)
            rows.append({
                "text_ede": " ".join(es[i0:i1]), "text_vi": " ".join(vs[j0:j1]),
                "source": "aligned_vov", "doc_id": doc_id, "bead": f"{i1 - i0}-{j1 - j0}",
                "cost": round(cost, 3), "needs_review": cost > REVIEW_COST,
                "ede_url": p.ede_url, "vi_url": p.vi_url,
                "verified": "",  # điền: ok / sửa / bỏ — do người đọc kiểm tra
            })
    out = pd.DataFrame(rows)
    out.insert(0, "id", range(1, len(out) + 1))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    out.to_csv(a.out, index=False, encoding="utf-8-sig")
    nr = int(out.needs_review.sum()) if len(out) else 0
    print(f"[ok] {len(out)} cặp -> {a.out}  ({nr} dòng needs_review)")


if __name__ == "__main__":
    main()
