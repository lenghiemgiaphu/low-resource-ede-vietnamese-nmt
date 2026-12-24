"""Đồ thị gần-trùng, tỉ lệ nhiễm kỳ vọng khi chia ngẫu nhiên, và cách chia không rò rỉ.

Định nghĩa. Mỗi cặp câu là một đỉnh. Hai đỉnh nối cạnh ở ngưỡng tau nếu độ giống
(Jaccard trên tập 4-gram ký tự) của phía Ê Đê HOẶC phía Việt >= tau. Một câu test bị
"nhiễm" nếu có ít nhất một láng giềng nằm trong train.

Mệnh đề (exact, không cần giả định về cụm). Chia ngẫu nhiên đều N câu, train có n câu.
Với một câu test bậc d trong đồ thị:
        P(sạch | d) = C(N-1-d, n) / C(N-1, n)
vì n câu train là một tập con đều của N-1 câu còn lại và phải tránh cả d láng giềng.
Lấy trung bình trên mọi đỉnh được tỉ lệ nhiễm kỳ vọng; chỉ phụ thuộc phân bố bậc.
(Tests kiểm tra công thức bằng liệt kê vét cạn và Monte Carlo. Phần chứng minh trong
báo cáo: tác giả tự viết.)
"""
import re

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.special import gammaln

from utils import WORD, dedup_key

NGRAM = 4


def shingles(text: str, n: int = NGRAM) -> set:
    """Tập n-gram ký tự của câu đã chuẩn hóa (thường, bỏ dấu câu), có đệm hai đầu."""
    s = f" {dedup_key(text)} "
    if len(s) <= n:
        return {s}
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def _incidence(sets, vocab):
    indptr, indices = [0], []
    for st in sets:
        indices.extend(vocab.setdefault(g, len(vocab)) for g in st)
        indptr.append(len(indices))
    return indices, indptr


def shingle_matrix(texts, vocab=None):
    vocab = {} if vocab is None else vocab
    ind, ptr = _incidence([shingles(t) for t in texts], vocab)
    return sparse.csr_matrix((np.ones(len(ind), dtype=np.float32), ind, ptr),
                             shape=(len(texts), len(vocab)))


def cross_similarity(A, B, tau, block=1000):
    """Trả về ma trận thưa Jaccard(A_i, B_j), chỉ giữ giá trị >= tau. Tính chính xác."""
    width = max(A.shape[1], B.shape[1])
    A, B = A.copy(), B.copy()
    A.resize(A.shape[0], width)
    B.resize(B.shape[0], width)
    sa, sb = np.asarray(A.sum(1)).ravel(), np.asarray(B.sum(1)).ravel()
    BT = B.T.tocsr()
    out = []
    for s in range(0, A.shape[0], block):
        inter = (A[s:s + block] @ BT).tocoo()
        jac = inter.data / (sa[s + inter.row] + sb[inter.col] - inter.data)
        keep = jac >= tau - 1e-6
        out.append(sparse.csr_matrix((jac[keep], (inter.row[keep], inter.col[keep])),
                                     shape=inter.shape))
    return sparse.vstack(out).tocsr()


def similarity_graph(ede, vi, tau_min=0.5):
    """Đồ thị đối xứng, trọng số = max(sim_ede, sim_vi), không có khuyên."""
    G = None
    for texts in (ede, vi):
        M = shingle_matrix(texts)
        S = cross_similarity(M, M, tau_min)
        G = S if G is None else G.maximum(S)
    G = G.tolil()
    G.setdiag(0)
    G = G.tocsr()
    G.eliminate_zeros()
    return G


def threshold(G, tau):
    H = G.copy()
    H.data = np.where(H.data >= tau - 1e-6, 1.0, 0.0).astype(np.float32)
    H.eliminate_zeros()
    return H


def degrees(G):
    return np.diff(G.indptr)


def prob_clean(d, N, n_train):
    """C(N-1-d, n) / C(N-1, n), tính qua log-gamma; = 0 khi không đủ chỗ tránh láng giềng."""
    d = np.asarray(d, dtype=float)
    M = N - 1
    room = M - d - n_train
    with np.errstate(invalid="ignore"):
        lp = (gammaln(M - d + 1) - gammaln(room + 1)) - (gammaln(M + 1) - gammaln(M - n_train + 1))
    return np.where(room >= 0, np.exp(np.where(room >= 0, lp, 0.0)), 0.0)


def expected_contamination(deg, n_train):
    return float(1 - prob_clean(deg, len(deg), n_train).mean())


def observed_contamination(G, is_train, is_test):
    hit = np.asarray(G[is_test] @ is_train.astype(np.float32)).ravel() > 0
    return hit


def monte_carlo_contamination(G, n_train, n_test, reps=200, seed=0):
    rng, N, out = np.random.default_rng(seed), G.shape[0], []
    for _ in range(reps):
        p = rng.permutation(N)
        tr = np.zeros(N, bool)
        tr[p[:n_train]] = True
        out.append(observed_contamination(G, tr, p[n_train:n_train + n_test]).mean())
    return np.array(out)


def clean_split(G, strata, eligible, n_test, n_dev, seed=0, max_component=20):
    """Chia không rò rỉ: mỗi thành phần liên thông nằm trọn trong một tập.

    Quota từng tầng (strata) tỉ lệ với số câu `eligible`. Thành phần lớn hơn
    `max_component` hoặc chứa câu không hợp lệ luôn vào train. Trả về mảng nhãn.
    """
    N = G.shape[0]
    strata, eligible = np.asarray(strata), np.asarray(eligible, bool)
    _, comp = connected_components(G, directed=False)
    size = np.bincount(comp)
    bad = np.bincount(comp, weights=~eligible) > 0
    usable = [c for c in range(len(size)) if not bad[c] and size[c] <= max_component]
    members = {}
    order = np.argsort(comp, kind="stable")
    bounds = np.concatenate([[0], np.cumsum(size)])
    for c in usable:
        members[c] = order[bounds[c]:bounds[c + 1]]
    np.random.default_rng(seed).shuffle(usable)
    names, cnt = np.unique(strata[eligible], return_counts=True)
    label = np.full(N, "train", dtype=object)
    for split, total in (("test", n_test), ("dev", n_dev)):
        quota = {s: int(round(total * c / cnt.sum())) for s, c in zip(names, cnt)}
        rest = []
        for c in usable:
            need = {}
            for s in strata[members[c]]:
                need[s] = need.get(s, 0) + 1
            if all(quota[s] >= k for s, k in need.items()):
                label[members[c]] = split
                for s, k in need.items():
                    quota[s] -= k
            else:
                rest.append(c)
        usable = rest
    return label, comp


_WORD = re.compile(WORD)


def oov_rate(train_texts, texts):
    """Tỉ lệ lượt từ của `texts` không xuất hiện trong train (chỉ cần một phía, không cần đáp án)."""
    vocab = {w for t in train_texts for w in _WORD.findall(dedup_key(t))}
    toks = [w for t in texts for w in _WORD.findall(dedup_key(t))]
    return sum(w not in vocab for w in toks) / max(len(toks), 1)
